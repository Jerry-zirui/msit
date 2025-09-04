# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
完整的单元测试用例：覆盖msmodelslim/app/analysis和msmodelslim/app/analysis_service下所有代码

该测试文件旨在提供完整的代码覆盖率，包括：
1. LayerAnalysisApplication类的所有方法和边界情况
2. 所有分析方法的实现（Quantile、Std、Kurtosis）
3. LayerSelectorAnalysisService的完整功能
4. 所有辅助函数和工具类
5. 异常处理和错误情况
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
import torch
import torch.nn as nn

from msmodelslim.app.base import DeviceType
from msmodelslim.app.analysis import LayerAnalysisApplication
from msmodelslim.app.analysis.application import AnalysisMetrics
from msmodelslim.app.analysis_service import BaseAnalysisService, LayerSelectorAnalysisService
from msmodelslim.app.analysis_service.analysis_methods import (
    AnalysisTargetMatcher,
    LayerAnalysisMethod,
    QuantileAnalysisMethod,
    StdAnalysisMethod,
    KurtosisAnalysisMethod,
    AnalysisMethodFactory,
    kurtosis
)
from msmodelslim.app.analysis_service.layer_selector import (
    AnalysisResult,
    get_tokenized_data
)
from msmodelslim.utils.exception import SchemaValidateError


class TestAnalysisMetrics(unittest.TestCase):
    """测试AnalysisMetrics枚举"""

    def test_enum_values(self):
        """测试枚举值"""
        self.assertEqual(AnalysisMetrics.STD.value, 'std')
        self.assertEqual(AnalysisMetrics.QUANTILE.value, 'quantile')
        self.assertEqual(AnalysisMetrics.KURTOSIS.value, 'kurtosis')

    def test_enum_membership(self):
        """测试枚举成员"""
        self.assertIn(AnalysisMetrics.STD, AnalysisMetrics)
        self.assertIn(AnalysisMetrics.QUANTILE, AnalysisMetrics)
        self.assertIn(AnalysisMetrics.KURTOSIS, AnalysisMetrics)


class TestLayerAnalysisApplication(unittest.TestCase):
    """测试LayerAnalysisApplication类的完整功能"""

    def setUp(self):
        """测试前的准备工作"""
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_dir = Path(self.temp_dir) / "lab_calib"
        self.dataset_dir.mkdir()

        # 创建模拟的服务和模型工厂
        self.mock_service = MagicMock()
        self.mock_model_factory = MagicMock()

        self.app = LayerAnalysisApplication(
            analysis_service=self.mock_service,
            model_factory=self.mock_model_factory
        )

    def tearDown(self):
        """测试后的清理工作"""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_init(self):
        """测试初始化"""
        self.assertEqual(self.app.analysis_service, self.mock_service)
        self.assertEqual(self.app.model_factory, self.mock_model_factory)

    def test_analyze_valid_string_metrics(self):
        """测试analyze方法使用有效字符串metrics"""
        # 设置模拟返回值
        mock_model = MagicMock()
        self.mock_model_factory.return_value.return_value = mock_model
        self.mock_service.analyze.return_value = {"layers": ["layer1", "layer2"]}

        result = self.app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.dataset_dir / "model",
            patterns=["*"],
            device=DeviceType.NPU,
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        self.assertEqual(result, {"layers": ["layer1", "layer2"]})

    def test_analyze_valid_enum_metrics(self):
        """测试analyze方法使用有效枚举metrics"""
        # 设置模拟返回值
        mock_model = MagicMock()
        self.mock_model_factory.return_value.return_value = mock_model
        self.mock_service.analyze.return_value = {"layers": ["layer1", "layer2"]}

        result = self.app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.dataset_dir / "model",
            patterns=["*"],
            device=DeviceType.NPU,
            metrics=AnalysisMetrics.KURTOSIS,
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        self.assertEqual(result, {"layers": ["layer1", "layer2"]})

    def test_analyze_invalid_model_type(self):
        """测试无效的model_type参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type=123,  # 无效类型
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("model_type must be a string", str(cm.exception))

    def test_analyze_invalid_model_path(self):
        """测试无效的model_path参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path="invalid_path",  # 无效类型
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("model_path must be a Path", str(cm.exception))

    def test_analyze_invalid_patterns(self):
        """测试无效的patterns参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns="invalid",  # 无效类型
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("patterns must be a list", str(cm.exception))

    def test_analyze_invalid_device(self):
        """测试无效的device参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device="invalid",  # 无效类型
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("device must be a DeviceType", str(cm.exception))

    def test_analyze_invalid_metrics_string(self):
        """测试无效的字符串metrics参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="invalid_metrics",  # 无效值
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("metrics must be one of", str(cm.exception))

    def test_analyze_invalid_metrics_type(self):
        """测试无效类型的metrics参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics=123,  # 无效类型
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("metrics must be a string or AnalysisMetrics enum", str(cm.exception))

    def test_analyze_invalid_calib_dataset_format(self):
        """测试无效的calib_dataset文件格式"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="invalid.txt",  # 无效格式
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("Unsupported file format", str(cm.exception))

    def test_analyze_invalid_calib_dataset_type(self):
        """测试无效的calib_dataset类型"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset=123,  # 无效类型
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("calib_dataset must be a string", str(cm.exception))

    def test_analyze_invalid_topk(self):
        """测试无效的topk参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=0,  # 无效值
                trust_remote_code=False
            )
        self.assertIn("disable_level must be a integer greater than 0", str(cm.exception))

    def test_analyze_invalid_topk_type(self):
        """测试无效的topk类型"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk="invalid",  # 无效类型
                trust_remote_code=False
            )
        self.assertIn("disable_level must be a integer greater than 0", str(cm.exception))

    def test_analyze_invalid_trust_remote_code(self):
        """测试无效的trust_remote_code参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code="invalid"  # 无效类型
            )
        self.assertIn("trust_remote_code must be a bool", str(cm.exception))


class TestBaseAnalysisService(unittest.TestCase):
    """测试BaseAnalysisService抽象基类"""

    def test_abstract_methods(self):
        """测试抽象方法定义"""
        # 确保BaseAnalysisService是抽象类
        with self.assertRaises(TypeError):
            BaseAnalysisService(None)

        # 验证抽象方法存在
        self.assertTrue(hasattr(BaseAnalysisService, 'analyze'))
        self.assertTrue(hasattr(BaseAnalysisService, 'export_results'))


class TestAnalysisTargetMatcher(unittest.TestCase):
    """测试AnalysisTargetMatcher类"""

    def test_get_linear_conv_layers(self):
        """测试获取线性层和卷积层"""
        # 创建测试模型
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.Conv2d(3, 64, 3),
            nn.ReLU(),
            nn.Linear(5, 2)
        )

        layers = AnalysisTargetMatcher.get_linear_conv_layers(model)
        expected = ['0', '1', '3']  # Linear和Conv2d层的名称
        self.assertEqual(layers, expected)

    def test_filter_layers_by_patterns(self):
        """测试按模式过滤层"""
        layer_names = ['layer1', 'attention.layer2', 'mlp.layer3', 'other.layer4']

        # 测试通配符模式
        filtered = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['*'])
        self.assertEqual(filtered, layer_names)

        # 测试具体模式
        filtered = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['attention.*'])
        self.assertEqual(filtered, ['attention.layer2'])

        # 测试多个模式
        filtered = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['attention.*', 'mlp.*'])
        self.assertEqual(filtered, ['attention.layer2', 'mlp.layer3'])

        # 测试空模式列表
        filtered = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, [])
        self.assertEqual(filtered, layer_names)

        # 测试无匹配模式
        filtered = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['nonexistent.*'])
        self.assertEqual(filtered, [])


class TestQuantileAnalysisMethod(unittest.TestCase):
    """测试QuantileAnalysisMethod类"""

    def setUp(self):
        """测试前的准备工作"""
        self.method = QuantileAnalysisMethod(sample_step=10)

    def test_name_property(self):
        """测试name属性"""
        self.assertEqual(self.method.name, "quantile")

    def test_compute_score(self):
        """测试compute_score方法"""
        # 创建测试数据
        layer_data = {
            'tensor': [torch.randn(100, 1)],
            'device': torch.device('cpu')
        }

        score = QuantileAnalysisMethod.compute_score(layer_data)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0)

    def test_get_hook(self):
        """测试get_hook方法"""
        hook_func = self.method.get_hook()
        self.assertTrue(callable(hook_func))

    def test_get_quantile_score_static(self):
        """测试get_quantile_score静态方法"""
        # 创建测试张量
        act = torch.randn(1000)
        device = torch.device('cpu')

        score = QuantileAnalysisMethod.get_quantile_score(act, device)
        self.assertIsInstance(score, float)


class TestStdAnalysisMethod(unittest.TestCase):
    """测试StdAnalysisMethod类"""

    def test_name_property(self):
        """测试name属性"""
        method = StdAnalysisMethod()
        self.assertEqual(method.name, "std")

    def test_compute_score_normal_case(self):
        """测试正常情况下的compute_score"""
        layer_data = {
            't_max': torch.tensor(1.0),
            't_min': torch.tensor(-1.0),
            'std': torch.tensor(0.5)
        }

        score = StdAnalysisMethod.compute_score(layer_data)
        expected = 1.0 / 0.5
        self.assertAlmostEqual(score, expected)

    def test_compute_score_zero_std(self):
        """测试标准差为0的情况"""
        layer_data = {
            't_max': torch.tensor(1.0),
            't_min': torch.tensor(-1.0),
            'std': torch.tensor(0.0)
        }

        score = StdAnalysisMethod.compute_score(layer_data)
        self.assertEqual(score, 1.0)  # 返回abs_max

    def test_get_hook(self):
        """测试get_hook方法"""
        hook_func = StdAnalysisMethod.get_hook()
        self.assertTrue(callable(hook_func))


class TestKurtosisAnalysisMethod(unittest.TestCase):
    """测试KurtosisAnalysisMethod类"""

    def setUp(self):
        """测试前的准备工作"""
        self.method = KurtosisAnalysisMethod(sample_step=10)

    def test_name_property(self):
        """测试name属性"""
        self.assertEqual(self.method.name, "kurtosis")

    def test_get_hook(self):
        """测试get_hook方法"""
        hook_func = self.method.get_hook()
        self.assertTrue(callable(hook_func))


class TestAnalysisMethodFactory(unittest.TestCase):
    """测试AnalysisMethodFactory类"""

    def test_create_method_quantile(self):
        """测试创建quantile方法"""
        method = AnalysisMethodFactory.create_method('quantile')
        self.assertIsInstance(method, QuantileAnalysisMethod)
        self.assertEqual(method.name, 'quantile')

    def test_create_method_std(self):
        """测试创建std方法"""
        method = AnalysisMethodFactory.create_method('std')
        self.assertIsInstance(method, StdAnalysisMethod)
        self.assertEqual(method.name, 'std')

    def test_create_method_kurtosis(self):
        """测试创建kurtosis方法"""
        method = AnalysisMethodFactory.create_method('kurtosis')
        self.assertIsInstance(method, KurtosisAnalysisMethod)
        self.assertEqual(method.name, 'kurtosis')

    def test_create_method_with_params(self):
        """测试创建方法时传递参数"""
        method = AnalysisMethodFactory.create_method('quantile', sample_step=50)
        self.assertIsInstance(method, QuantileAnalysisMethod)
        self.assertEqual(method.sample_step, 50)

    def test_create_method_invalid(self):
        """测试创建无效方法"""
        with self.assertRaises(ValueError) as cm:
            AnalysisMethodFactory.create_method('invalid_method')
        self.assertIn("Unsupported analysis method", str(cm.exception))
        self.assertIn("invalid_method", str(cm.exception))

    def test_register_method(self):
        """测试注册新方法"""
        class TestMethod(LayerAnalysisMethod):
            @property
            def name(self):
                return "test"

            def get_hook(self):
                return lambda: None

            def compute_score(self, layer_data):
                return 0.0

        # 注册新方法
        AnalysisMethodFactory.register_method('test', TestMethod)

        # 创建新方法
        method = AnalysisMethodFactory.create_method('test')
        self.assertIsInstance(method, TestMethod)
        self.assertEqual(method.name, 'test')

    def test_register_invalid_method(self):
        """测试注册无效方法类"""
        with self.assertRaises(TypeError):
            AnalysisMethodFactory.register_method('invalid', str)

    def test_get_supported_methods(self):
        """测试获取支持的方法列表"""
        methods = AnalysisMethodFactory.get_supported_methods()
        expected = ['quantile', 'std', 'kurtosis']
        self.assertEqual(methods, expected)


class TestKurtosisFunction(unittest.TestCase):
    """测试kurtosis函数"""

    def test_kurtosis_with_dim(self):
        """测试指定维度的峰度计算"""
        x = torch.randn(10, 100)
        result = kurtosis(x, dim=1)
        self.assertEqual(result.shape, (10,))

    def test_kurtosis_with_keepdim(self):
        """测试保持维度的峰度计算"""
        x = torch.randn(10, 100)
        result = kurtosis(x, dim=1, keepdim=True)
        self.assertEqual(result.shape, (10, 1))


class TestAnalysisResult(unittest.TestCase):
    """测试AnalysisResult类"""

    def setUp(self):
        """测试前的准备工作"""
        self.layer_scores = [
            {'name': 'layer1', 'score': 0.8},
            {'name': 'layer2', 'score': 0.6},
            {'name': 'layer3', 'score': 0.9}
        ]
        self.result = AnalysisResult(self.layer_scores, 'std', ['*'])

    def test_init(self):
        """测试初始化"""
        self.assertEqual(self.result.layer_scores, self.layer_scores)
        self.assertEqual(self.result.method, 'std')
        self.assertEqual(self.result.patterns, ['*'])

    def test_get_sorted_layers_ascending(self):
        """测试升序排序"""
        sorted_layers = self.result.get_sorted_layers(reverse=False)
        expected_scores = [0.6, 0.8, 0.9]
        actual_scores = [layer['score'] for layer in sorted_layers]
        self.assertEqual(actual_scores, expected_scores)

    def test_get_sorted_layers_descending(self):
        """测试降序排序"""
        sorted_layers = self.result.get_sorted_layers(reverse=True)
        expected_scores = [0.9, 0.8, 0.6]
        actual_scores = [layer['score'] for layer in sorted_layers]
        self.assertEqual(actual_scores, expected_scores)


class TestLayerSelectorAnalysisService(unittest.TestCase):
    """测试LayerSelectorAnalysisService类"""

    def setUp(self):
        """测试前的准备工作"""
        self.mock_dataset_loader = MagicMock()
        self.service = LayerSelectorAnalysisService(self.mock_dataset_loader)

    def test_init(self):
        """测试初始化"""
        self.assertEqual(self.service.dataset_loader, self.mock_dataset_loader)

    def test_analyze_invalid_model(self):
        """测试无效的model参数"""
        with self.assertRaises(SchemaValidateError) as cm:
            self.service.analyze(
                model="invalid_model",  # 无效类型
                patterns=['*'],
                analysis_config={'metrics': 'std'}
            )
        self.assertIn("model must be a BaseModelAdapter", str(cm.exception))

    def test_export_results(self):
        """测试export_results方法"""
        result = AnalysisResult([
            {'name': 'layer1', 'score': 0.8},
            {'name': 'layer2', 'score': 0.6}
        ], 'std', ['*'])

        # 应该不抛出异常
        self.service.export_results(result, disable_level=2)

    def test_prepare_calibration_data_with_dataset(self):
        """测试准备校准数据（有数据集）"""
        mock_model = MagicMock()
        mock_model.device.value = 'cpu'
        self.mock_dataset_loader.get_dataset_by_name.return_value = ['test data']

        with patch('msmodelslim.app.analysis_service.layer_selector.get_tokenized_data') as mock_get_tokenized:
            mock_get_tokenized.return_value = ['tokenized_data']

            data = self.service._prepare_calibration_data(mock_model, 'test.jsonl')

            self.assertEqual(data, ['tokenized_data'])
            self.mock_dataset_loader.get_dataset_by_name.assert_called_once_with('test.jsonl')

    def test_prepare_calibration_data_without_dataset(self):
        """测试准备校准数据（无数据集）"""
        mock_model = MagicMock()

        data = self.service._prepare_calibration_data(mock_model, None)

        self.assertIsNone(data)

    def test_get_target_layers(self):
        """测试获取目标层"""
        # 创建测试模型
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2)
        )

        target_layers = self.service._get_target_layers(model, ['*'])
        expected = ['0', '2']  # Linear层的名称
        self.assertEqual(target_layers, expected)

    def test_get_target_layers_with_patterns(self):
        """测试使用模式获取目标层"""
        # 创建测试模型
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2)
        )
        model.named_modules = lambda: [
            ('layer1', model[0]),
            ('attention.layer2', model[2])
        ]

        target_layers = self.service._get_target_layers(model, ['attention.*'])
        self.assertEqual(target_layers, ['attention.layer2'])

    def test_get_target_layers_no_match(self):
        """测试无匹配层的情况"""
        model = nn.Sequential(nn.ReLU())  # 只有激活层

        target_layers = self.service._get_target_layers(model, ['*'])
        self.assertEqual(target_layers, [])


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)