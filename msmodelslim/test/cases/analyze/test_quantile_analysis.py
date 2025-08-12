# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
测试用例：验证QuantileAnalysisMethod的compute_score计算正确性
"""

import unittest
import numpy as np
import torch
import torch.nn as nn

from msmodelslim.app.analysis_service.analysis_methods import (
    QuantileAnalysisMethod
)


class TestQuantileAnalysisEndToEnd(unittest.TestCase):
    """端到端测试QuantileAnalysisMethod"""

    def setUp(self):
        """测试前的准备工作"""
        try:
            self.method = QuantileAnalysisMethod()
        except ImportError:
            self.skipTest("Quantile method is not supported in current CANN version")

    def test_end_to_end_normal_distribution(self):
        """端到端测试正态分布数据"""
        hook = self.method.get_hook()
        stats_dict = {}

        # 生成正态分布数据
        np.random.seed(42)
        normal_data = np.random.normal(0, 1, 1000)
        input_tensor = torch.tensor(normal_data, dtype=torch.float32).reshape(10, 100)

        # 多次调用hook收集数据
        for i in range(5):
            hook(None, input_tensor, None, "test_layer", stats_dict)

        # 计算分数
        score = self.method.compute_score(stats_dict["test_layer"])

        # 验证分数是合理的
        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, 0)

        # 对于正态分布，range_param应该在合理范围内
        self.assertLess(score, 10.0)

    def test_end_to_end_uniform_distribution(self):
        """端到端测试均匀分布数据"""
        hook = self.method.get_hook()
        stats_dict = {}

        # 生成均匀分布数据
        np.random.seed(42)
        uniform_data = np.random.uniform(-1, 1, 1000)
        input_tensor = torch.tensor(uniform_data, dtype=torch.float32).reshape(10, 100)

        # 多次调用hook收集数据
        for i in range(5):
            hook(None, input_tensor, None, "test_layer", stats_dict)

        # 计算分数
        score = self.method.compute_score(stats_dict["test_layer"])

        # 验证分数是合理的
        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, 0)

        # 对于均匀分布，range_param应该在合理范围内
        self.assertLess(score, 5.0)


class TestQuantileAnalysisMathematicalCorrectness(unittest.TestCase):
    """测试QuantileAnalysisMethod的数学正确性"""

    def setUp(self):
        """测试前的准备工作"""
        try:
            self.method = QuantileAnalysisMethod()
        except ImportError:
            self.skipTest("Quantile method is not supported in current CANN version")

    def test_quantile_calculation_correctness(self):
        """验证分位数计算的正确性"""
        # 创建已知分布的数据
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        tensor_data = torch.tensor(data, dtype=torch.float32)
        device = torch.device('cpu')

        layer_data = {
            'tensor': [tensor_data],
            'device': device
        }

        # 手动计算预期结果
        act_max = torch.max(torch.abs(tensor_data))  # 12
        sorted_data = torch.sort(tensor_data)[0]     # [1,2,3,4,5,6,7,8,9,10,11,12]
        n = len(sorted_data)                         # 12
        q1_idx = n // 4                             # 3
        q3_idx = q1_idx * 3                         # 9

        q1 = sorted_data[q1_idx]  # sorted_data[3] = 4
        q3 = sorted_data[q3_idx]  # sorted_data[9] = 10
        iqr = q3 - q1             # 10 - 4 = 6

        expected_score = 2 * act_max.item() / 254 / iqr.item()  # 2*12/254/6 ≈ 0.0157

        score = self.method.compute_score(layer_data)

        # 验证计算结果
        self.assertAlmostEqual(score, expected_score, delta=1e-6)

    def test_consistency_with_different_batch_sizes(self):
        """测试不同批次大小下的一致性"""
        hook = self.method.get_hook()

        # 生成测试数据
        np.random.seed(42)
        base_data = np.random.normal(0, 1, 1000)

        batch_sizes = [1, 5, 10, 20]
        scores = []

        for batch_size in batch_sizes:
            stats_dict = {}

            # 重塑数据
            input_tensor = torch.tensor(base_data, dtype=torch.float32).reshape(batch_size, -1)

            # 收集数据
            for i in range(3):
                hook(None, input_tensor, None, f"layer_{batch_size}", stats_dict)

            # 计算分数
            score = self.method.compute_score(stats_dict[f"layer_{batch_size}"])
            scores.append(score)

        # 不同批次大小下的分数应该相对一致
        for i in range(1, len(scores)):
            self.assertAlmostEqual(scores[i], scores[0], delta=0.5)

    def test_score_behavior_with_outliers(self):
        """测试分数对异常值的行为"""
        # 测试有异常值的数据
        normal_data = torch.randn(980) * 0.1
        outlier_data = torch.cat([normal_data, torch.tensor([10.0, -10.0, 15.0, -15.0])])

        layer_data = {
            'tensor': [outlier_data],
            'device': torch.device('cpu')
        }

        score = self.method.compute_score(layer_data)

        # 验证分数是合理的
        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, 0)


if __name__ == '__main__':
    unittest.main()