import unittest
from unittest.mock import patch, MagicMock

class TestInitPy(unittest.TestCase):

    def setUp(self):
        # Set up mock hooker lists before importing
        self.model_hookers_patcher = patch(
            'msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers.model_hookers', 
            [])
        self.batch_hookers_patcher = patch(
            'msserviceprofiler.vllm_profiler.vllm_profiler_core.batch_hookers.batch_hookers', 
            [])
        self.kvcache_hookers_patcher = patch(
            'msserviceprofiler.vllm_profiler.vllm_profiler_core.kvcache_hookers.kvcache_hookers', 
            [])
        self.request_hookers_patcher = patch(
            'msserviceprofiler.vllm_profiler.vllm_profiler_core.request_hookers.request_hookers', 
            [])

        # Start all patchers
        self.model_hookers_patcher.start()
        self.batch_hookers_patcher.start()
        self.kvcache_hookers_patcher.start()
        self.request_hookers_patcher.start()

        # Import after patching
        from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
        self.all_hookers = all_hookers

    def tearDown(self):
        # Stop all patchers
        self.model_hookers_patcher.stop()
        self.batch_hookers_patcher.stop()
        self.kvcache_hookers_patcher.stop()
        self.request_hookers_patcher.stop()

    def test_empty_hookers(self):
        self.assertEqual(len(self.all_hookers), 0)

    def test_hooker_initialization(self):
        # Create mock hookers
        mock_hookers = []
        for patcher in [self.model_hookers_patcher, self.batch_hookers_patcher,
                       self.kvcache_hookers_patcher, self.request_hookers_patcher]:
            mock_hooker = MagicMock()
            mock_hooker.return_value.support_version.return_value = True
            patcher.new_value.append(mock_hooker)
            mock_hookers.append(mock_hooker)

        # Re-import to get updated hookers
        from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
        self.all_hookers = all_hookers

        # Verify all hookers are combined
        self.assertEqual(len(self.all_hookers), 4)
        
        # Verify each hooker was initialized
        for mock_hooker in mock_hookers:
            mock_hooker.assert_called_once()
            mock_instance = mock_hooker.return_value
            mock_instance.support_version.assert_called_once_with("0.8.4")
            mock_instance.init.assert_called_once()

    def test_unsupported_version(self):
        # Setup one hooker to not support the version
        mock_hooker = MagicMock()
        mock_hooker.return_value.support_version.return_value = False
        self.kvcache_hookers_patcher.new_value.append(mock_hooker)

        # Re-import to get updated hookers
        from msserviceprofiler.vllm_profiler.vllm_profiler_0_8_4 import all_hookers
        self.all_hookers = all_hookers

        # Verify init wasn't called for unsupported version
        mock_instance = mock_hooker.return_value
        mock_instance.support_version.assert_called_once_with("0.8.4")
        mock_instance.init.assert_not_called()
