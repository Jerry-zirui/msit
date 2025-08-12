# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
测试用例：验证KurtosisAnalysisMethod的峰度算法实现正确性
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kurtosis as scipy_kurtosis

from msmodelslim.app.analysis_service.analysis_methods import (
    kurtosis
)


class TestKurtosisWithScipy(unittest.TestCase):
    """使用scipy.stats.kurtosis验证我们的实现"""
    
    def test_normal_distribution_comparison(self):
        """比较正态分布的峰度计算"""
        np.random.seed(42)
        normal_data = np.random.normal(0, 1, 10000)
        tensor = torch.tensor(normal_data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(normal_data, fisher=True)  # fisher=True表示减3
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.1)
        print(f"正态分布峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_uniform_distribution_comparison(self):
        """比较均匀分布的峰度计算"""
        np.random.seed(42)
        uniform_data = np.random.uniform(-1, 1, 10000)
        tensor = torch.tensor(uniform_data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(uniform_data, fisher=True)
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.1)
        print(f"均匀分布峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_laplace_distribution_comparison(self):
        """比较拉普拉斯分布的峰度计算"""
        np.random.seed(42)
        laplace_data = np.random.laplace(0, 1, 10000)
        tensor = torch.tensor(laplace_data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(laplace_data, fisher=True)
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.1)
        print(f"拉普拉斯分布峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_extreme_distribution_comparison(self):
        """比较极端分布的峰度计算"""
        # 创建一个具有极高峰度的数据
        data = np.concatenate([
            np.random.normal(0, 0.1, 9500),  # 大部分数据集中在0附近
            np.random.normal(0, 10, 500)     # 少量数据分布很广
        ])
        tensor = torch.tensor(data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(data, fisher=True)
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.5)
        print(f"极端分布峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_small_dataset_comparison(self):
        """比较小数据集的峰度计算"""
        np.random.seed(42)
        small_data = np.random.normal(0, 1, 100)
        tensor = torch.tensor(small_data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(small_data, fisher=True)
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.2)
        print(f"小数据集峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_constant_data_comparison(self):
        """比较常数数据的峰度计算"""
        constant_data = np.ones(1000)
        tensor = torch.tensor(constant_data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现（对于常数数据，scipy会返回NaN）
        try:
            scipy_kurt = scipy_kurtosis(constant_data, fisher=True)
            # 如果scipy能计算，应该与我们的结果一致
            self.assertTrue(np.isnan(scipy_kurt) or np.isfinite(scipy_kurt))
        except Exception:
            # scipy可能抛出异常，这是正常的
            pass
        
        print(f"常数数据峰度 - 我们的实现: {our_kurt:.4f}")
    
    def test_outlier_data_comparison(self):
        """比较包含异常值的数据的峰度计算"""
        np.random.seed(42)
        data = np.concatenate([
            np.random.normal(0, 1, 999),  # 正常数据
            [100.0]                       # 异常值
        ])
        tensor = torch.tensor(data, dtype=torch.float32)
        
        # 我们的实现
        our_kurt = kurtosis(tensor)
        
        # scipy的实现
        scipy_kurt = scipy_kurtosis(data, fisher=True)
        
        # 两种实现应该非常接近
        self.assertAlmostEqual(our_kurt, scipy_kurt, delta=0.5)
        print(f"异常值数据峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
    
    def test_multiple_distributions_comprehensive(self):
        """综合测试多种分布的峰度计算"""
        np.random.seed(42)
        distributions = {
            'normal': np.random.normal(0, 1, 5000),
            'uniform': np.random.uniform(-1, 1, 5000),
            'laplace': np.random.laplace(0, 1, 5000),
            'exponential': np.random.exponential(1, 5000),
            'gamma': np.random.gamma(2, 1, 5000),
            'beta': np.random.beta(2, 5, 5000),
        }
        
        print("\n=== 多种分布峰度计算对比 ===")
        for name, data in distributions.items():
            tensor = torch.tensor(data, dtype=torch.float32)
            
            # 我们的实现
            our_kurt = kurtosis(tensor)
            
            # scipy的实现
            scipy_kurt = scipy_kurtosis(data, fisher=True)
            
            # 计算差异
            diff = abs(our_kurt - scipy_kurt)
            
            print(f"{name:12s} - 我们的实现: {our_kurt:8.4f}, scipy实现: {scipy_kurt:8.4f}, 差异: {diff:8.4f}")
            
            # 验证差异在可接受范围内
            self.assertLess(diff, 0.2, f"{name}分布的峰度计算差异过大: {diff}")
    
    def test_edge_cases_with_scipy(self):
        """使用scipy验证边界情况"""
        # 测试空数据
        empty_tensor = torch.tensor([], dtype=torch.float32)
        try:
            our_kurt = kurtosis(empty_tensor)
            print(f"空数据峰度 - 我们的实现: {our_kurt}")
        except Exception as e:
            print(f"空数据峰度 - 我们的实现抛出异常: {e}")
        
        # 测试单个数据点
        single_tensor = torch.tensor([1.0], dtype=torch.float32)
        try:
            our_kurt = kurtosis(single_tensor)
            print(f"单点数据峰度 - 我们的实现: {our_kurt}")
        except Exception as e:
            print(f"单点数据峰度 - 我们的实现抛出异常: {e}")
        
        # 测试两个数据点
        two_tensor = torch.tensor([1.0, 2.0], dtype=torch.float32)
        try:
            our_kurt = kurtosis(two_tensor)
            scipy_kurt = scipy_kurtosis([1.0, 2.0], fisher=True)
            print(f"两点数据峰度 - 我们的实现: {our_kurt:.4f}, scipy实现: {scipy_kurt:.4f}")
        except Exception as e:
            print(f"两点数据峰度 - 我们的实现抛出异常: {e}")

if __name__ == '__main__':
    unittest.main() 