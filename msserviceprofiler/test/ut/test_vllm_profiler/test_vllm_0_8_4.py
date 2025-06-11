import unittest
from unittest.mock import patch, MagicMock

class TestInitPy(unittest.TestCase):

    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', [])
    def test_empty_hookers(self, *_):
        # Import after patching to get empty lists
        from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
        self.assertEqual(len(all_hookers), 0)

    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', [MagicMock()])
    def test_hooker_initialization(self, *_):
        # Setup mock hookers
        mock_hookers = []
        for module in ['model_hookers', 'batch_hookers', 'kvcache_hookers', 'request_hookers']:
            mock_hooker = MagicMock()
            mock_hooker.return_value.support_version.return_value = True
            mock_hookers.append(mock_hooker)
            getattr(self, f'patch_{module}').start()[0].append(mock_hooker)

        # Import after patching
        from vllm_profiler.vllm_profiler_core import all_hookers

        # Verify all hookers are combined
        self.assertEqual(len(all_hookers), 4)
        
        # Verify each hooker was initialized
        for mock_hooker in mock_hookers:
            mock_hooker.assert_called_once()
            mock_instance = mock_hooker.return_value
            mock_instance.support_version.assert_called_once_with("0.8.4")
            mock_instance.init.assert_called_once()

    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', [MagicMock()])
    @patch('msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', [MagicMock()])
    def test_unsupported_version(self, *_):
        # Setup one hooker to not support the version
        mock_hooker = MagicMock()
        mock_hooker.return_value.support_version.return_value = False
        self.patch_kvcache_hookers.start()[0][0] = mock_hooker

        # Import after patching
        from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers

        # Verify init wasn't called for unsupported version
        mock_instance = mock_hooker.return_value
        mock_instance.support_version.assert_called_once_with("0.8.4")
        mock_instance.init.assert_not_called()
