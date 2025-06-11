import unittest
from unittest.mock import patch, MagicMock

class TestInit(unittest.TestCase):
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', [])
    def test_empty_hookers(self, *args):
        """测试空hooker列表情况"""
        from vllm_profiler.vllm_profiler_0_8_4 import all_hookers
        self.assertEqual(all_hookers, [])

    def test_single_hooker(self):
        """测试单个hooker初始化"""
        mock_hooker = MagicMock()
        mock_hooker.return_value.support_version.return_value = True
        
        with patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [mock_hooker]), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', []):
            
            # 必须重新import才能获取patch后的值
            import importlib
            import msserviceprofiler.vllm_profiler.vllm_profiler_core
            importlib.reload(vllm_profiler.vllm_profiler_core)
            
            from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
            self.assertEqual(len(all_hookers), 1)
            all_hookers[0].init.assert_called_once()