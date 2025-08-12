# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
测试用例：验证StdAnalysisMethod的compute_score计算正确性
"""

import unittest
import numpy as np
import torch
import torch.nn as nn

from msmodelslim.app.analysis_service.analysis_methods import (
    StdAnalysisMethod
)


class TestStdAnalysisEndToEnd(unittest.TestCase):
    """端到端测试StdAnalysisMethod"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.method = StdAnalysisMethod()
    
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
        # 理论上，对于标准正态分布，range_param ≈ 3-4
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


class TestStdAnalysisMathematicalCorrectness(unittest.TestCase):
    """测试StdAnalysisMethod的数学正确性"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.method = StdAnalysisMethod()

    def test_range_parameter_interpretation(self):
        """测试range_param的数学含义"""
        # range_param = abs_max / std 表示数据范围相对于标准差的比值
        # 这个比值越大，说明数据分布越不均匀
        
        # 测试不同分布类型的range_param
        distributions = {
            'normal': (torch.randn(1000) * 2),  # 正态分布
            'uniform': (torch.rand(1000) * 4 - 2),  # 均匀分布
            'sparse': torch.cat([torch.zeros(950), torch.randn(50) * 10]),  # 稀疏分布
        }
        
        hook = self.method.get_hook()
        
        for name, data in distributions.items():
            with self.subTest(distribution=name):
                stats_dict = {}
                
                # 收集数据
                input_tensor = data.reshape(10, 100)
                for i in range(3):
                    hook(None, input_tensor, None, f"layer_{name}", stats_dict)
                
                # 计算分数
                score = self.method.compute_score(stats_dict[f"layer_{name}"])
                
                # 验证分数是有限的
                self.assertTrue(np.isfinite(score))
                self.assertGreater(score, 0)
                
                print(f"{name}分布 - range_param: {score:.4f}")

if __name__ == '__main__':
    unittest.main() 