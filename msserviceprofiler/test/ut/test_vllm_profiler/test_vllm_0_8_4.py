import unittest
from unittest.mock import patch, MagicMock

class TestInitPy(unittest.TestCase):

    def test_empty_hookers(self):
        with patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', []):
            
            from vllm_profiler.vllm_profiler_0_8_4 import all_hookers
            self.assertEqual(len(all_hookers), 0)

    def test_hooker_initialization(self):
        # Create mock hookers
        mock_model_hooker = MagicMock()
        mock_model_hooker.return_value.support_version.return_value = True
        
        mock_batch_hooker = MagicMock()
        mock_batch_hooker.return_value.support_version.return_value = True
        
        mock_kvcache_hooker = MagicMock()
        mock_kvcache_hooker.return_value.support_version.return_value = True
        
        mock_request_hooker = MagicMock()
        mock_request_hooker.return_value.support_version.return_value = True

        with patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [mock_model_hooker]), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', [mock_batch_hooker]), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [mock_kvcache_hooker]), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', [mock_request_hooker]):
            
            from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
            self.assertEqual(len(all_hookers), 4)
            
            # Verify each hooker was initialized
            for mock_hooker in [mock_model_hooker, mock_batch_hooker, 
                               mock_kvcache_hooker, mock_request_hooker]:
                mock_hooker.assert_called_once()
                mock_instance = mock_hooker.return_value
                mock_instance.support_version.assert_called_once_with("0.8.4")
                mock_instance.init.assert_called_once()

    def test_unsupported_version(self):
        # Setup one hooker to not support the version
        mock_hooker = MagicMock()
        mock_hooker.return_value.support_version.return_value = False

        with patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [mock_hooker]), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', []), \
             patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', []):
            
            from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
            self.assertEqual(len(all_hookers), 1)
            
            # Verify init wasn't called for unsupported version
            mock_instance = mock_hooker.return_value
            mock_instance.support_version.assert_called_once_with("0.8.4")
            mock_instance.init.assert_not_called()

if __name__ == '__main__':
    unittest.main()