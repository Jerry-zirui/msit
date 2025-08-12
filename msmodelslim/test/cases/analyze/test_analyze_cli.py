# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
测试用例：验证analyze CLI接口的参数验证和功能正确性
"""

import unittest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import sys

from msmodelslim.app.base import DeviceType
from msmodelslim.utils.exception import SchemaValidateError


class TestLayerAnalysisApplication(unittest.TestCase):
    """测试LayerAnalysisApplication类的功能"""

    def setUp(self):
        """测试前的准备工作"""
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_dir = Path(self.temp_dir) / "lab_calib"
        self.dataset_dir.mkdir()
        
        self.custom_calib_dataset = os.path.join(self.temp_dir, "custom_calib.jsonl")
        with open(self.custom_calib_dataset, 'w') as f:
            f.write('{"data": "mock custom calibration data"}')

        # 创建模拟的校准数据集文件
        self.calib_file = self.dataset_dir / "boolq.jsonl"
        with open(self.calib_file, 'w') as f:
            f.write('{"data": "mock calibration data"}')

    def tearDown(self):
        """测试后的清理工作"""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_analyze_with_valid_parameters(self):
        """测试analyze方法使用有效参数"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        # 创建模拟的服务和模型工厂
        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 设置模拟返回值
        mock_model = MagicMock()
        mock_model_factory.return_value.return_value = mock_model
        mock_service.analyze.return_value = {"layers": ["layer1", "layer2"]}

        # 调用analyze方法
        result = app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.dataset_dir / "model",
            patterns=["*"],
            device=DeviceType.NPU,
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        # 验证结果
        self.assertEqual(result, {"layers": ["layer1", "layer2"]})

        # 验证模型工厂被正确调用
        mock_model_factory.assert_called_once()
        mock_model_factory.return_value.assert_called_once_with(
            model_type="Qwen2.5-7B-Instruct",
            ori_path=self.dataset_dir / "model",
            device=DeviceType.NPU,
            trust_remote_code=False
        )

        # 验证分析服务被正确调用
        mock_service.analyze.assert_called_once_with(
            model=mock_model,
            patterns=["*"],
            analysis_config={
                'metrics': 'std',
                'calib_dataset': 'boolq.jsonl',
                'method_params': {}
            }
        )

        # 验证结果导出
        mock_service.export_results.assert_called_once_with(result, 15)

    def test_analyze_with_valid_parameters(self):
        """测试analyze方法使用有效参数"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        # 创建模拟的服务和模型工厂
        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 设置模拟返回值
        mock_model = MagicMock()
        mock_model_factory.return_value.return_value = mock_model
        mock_service.analyze.return_value = {"layers": ["layer1", "layer2"]}

        # 调用analyze方法
        result = app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.dataset_dir / "model",
            patterns=["*"],
            device=DeviceType.NPU,
            metrics="std",
            calib_dataset=self.custom_calib_dataset,
            topk=15,
            trust_remote_code=False
        )

        # 验证结果
        self.assertEqual(result, {"layers": ["layer1", "layer2"]})

        # 验证模型工厂被正确调用
        mock_model_factory.assert_called_once()
        mock_model_factory.return_value.assert_called_once_with(
            model_type="Qwen2.5-7B-Instruct",
            ori_path=self.dataset_dir / "model",
            device=DeviceType.NPU,
            trust_remote_code=False
        )

        # 验证分析服务被正确调用
        mock_service.analyze.assert_called_once_with(
            model=mock_model,
            patterns=["*"],
            analysis_config={
                'metrics': 'std',
                'calib_dataset': self.custom_calib_dataset,
                'method_params': {}
            }
        )

        # 验证结果导出
        mock_service.export_results.assert_called_once_with(result, 15)

    def test_analyze_parameter_validation(self):
        """测试analyze方法的参数验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 测试无效的model_type类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type=123,  # 应该是字符串
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("model_type must be a string", str(context.exception))

        # 测试无效的model_path类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path="/invalid/path",  # 应该是Path对象
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("model_path must be a Path", str(context.exception))

        # 测试无效的patterns类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns="*",  # 应该是列表
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("patterns must be a list", str(context.exception))

        # 测试无效的device类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device="mmm",  # 应该是DeviceType枚举
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("device must be a DeviceType", str(context.exception))

        # 测试无效的metrics类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics=123,  # 应该是字符串
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("metrics must be a string", str(context.exception))

        # 测试无效的calib_dataset类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset=123,  # 应该是字符串
                topk=15,
                trust_remote_code=False
            )
        self.assertIn("calib_dataset must be a string", str(context.exception))

    def test_analyze_metrics_validation(self):
        """测试metrics参数验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 测试有效的metrics值
        valid_metrics = ['std', 'quantile', 'kurtosis']
        for valid_metric in valid_metrics:
            with self.subTest(metrics=valid_metric):
                # 这些应该不会抛出异常
                try:
                    app.analyze(
                        model_type="Qwen2.5-7B-Instruct",
                        model_path=self.dataset_dir / "model",
                        patterns=["*"],
                        device=DeviceType.NPU,
                        metrics=valid_metric,
                        calib_dataset="boolq.jsonl",
                        topk=15,
                        trust_remote_code=False
                    )
                except Exception as e:
                    # 如果抛出异常，应该是其他原因，不是metrics验证
                    self.assertNotIn("metrics must be one of", str(e))

        # 测试无效的metrics值
        invalid_metrics = ['invalid', 'mean', 'variance', '', 'STD', 'QUANTILE']
        for invalid_metric in invalid_metrics:
            with self.subTest(metrics=invalid_metric):
                with self.assertRaises(SchemaValidateError) as context:
                    app.analyze(
                        model_type="Qwen2.5-7B-Instruct",
                        model_path=self.dataset_dir / "model",
                        patterns=["*"],
                        device=DeviceType.NPU,
                        metrics=invalid_metric,
                        calib_dataset="boolq.jsonl",
                        topk=15,
                        trust_remote_code=False
                    )
                self.assertIn("metrics must be one of", str(context.exception))
                self.assertIn("['std', 'quantile', 'kurtosis']", str(context.exception))

    def test_analyze_calib_dataset_format_validation(self):
        """测试校准数据集文件格式验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 测试无效的文件格式
        invalid_formats = [
            "sample_calib.txt",
            "sample_calib.xml",
            "sample_calib.yaml",
            "sample_calib"
        ]

        for invalid_format in invalid_formats:
            with self.subTest(format=invalid_format):
                with self.assertRaises(SchemaValidateError) as context:
                    app.analyze(
                        model_type="Qwen2.5-7B-Instruct",
                        model_path=self.dataset_dir / "model",
                        patterns=["*"],
                        device=DeviceType.NPU,
                        metrics="std",
                        calib_dataset=invalid_format,
                        topk=15,
                        trust_remote_code=False
                    )
                self.assertIn("Unsupported file format", str(context.exception))
                self.assertIn("Only .json and .jsonl formats are supported", str(context.exception))

    def test_analyze_topk_validation(self):
        """测试topk参数验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 测试无效的topk值
        invalid_topk_values = [-1, -5]

        for invalid_topk in invalid_topk_values:
            with self.subTest(topk=invalid_topk):
                with self.assertRaises(SchemaValidateError) as context:
                    app.analyze(
                        model_type="Qwen2.5-7B-Instruct",
                        model_path=self.dataset_dir / "model",
                        patterns=["*"],
                        device=DeviceType.NPU,
                        metrics="std",
                        calib_dataset="boolq.jsonl",
                        topk=invalid_topk,
                        trust_remote_code=False
                    )
                self.assertIn("disable_level must be a integer greater than 0", str(context.exception))

    def test_analyze_trust_remote_code_validation(self):
        """测试trust_remote_code参数验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 测试无效的trust_remote_code类型
        with self.assertRaises(SchemaValidateError) as context:
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.dataset_dir / "model",
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code="true"  # 应该是布尔值
            )
        self.assertIn("trust_remote_code must be a bool", str(context.exception))

    def test_analyze_with_different_model_types(self):
        """测试analyze方法使用不同的模型类型"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(
            analysis_service=mock_service,
            model_factory=mock_model_factory,
            dataset_dir=self.dataset_dir
        )

        # 设置模拟返回值
        mock_model = MagicMock()
        mock_model_factory.return_value.return_value = mock_model
        mock_service.analyze.return_value = {"result": "success"}

        model_types = [
            "Qwen2.5-7B-Instruct",
            "Qwen-QwQ-32B",
            "Llama-2-7B",
            "GLM-4-9B"
        ]

        for model_type in model_types:
            with self.subTest(model_type=model_type):
                # 重置mock
                mock_model_factory.reset_mock()
                mock_service.reset_mock()

                result = app.analyze(
                    model_type=model_type,
                    model_path=self.dataset_dir / "model",
                    patterns=["*"],
                    device=DeviceType.NPU,
                    metrics="std",
                    calib_dataset="boolq.jsonl",
                    topk=15,
                    trust_remote_code=False
                )

                self.assertEqual(result, {"result": "success"})

                # 验证模型工厂被正确调用
                mock_model_factory.return_value.assert_called_once_with(
                    model_type=model_type,
                    ori_path=self.dataset_dir / "model",
                    device=DeviceType.NPU,
                    trust_remote_code=False
                )


if __name__ == '__main__':
    unittest.main()