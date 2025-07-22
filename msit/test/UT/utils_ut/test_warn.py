import unittest
import warnings
from unittest.mock import patch
from components.utils.warn import module_deprecated


class TestModuleDeprecated(unittest.TestCase):
    def setUp(self):
        warnings.resetwarnings()
        warnings.simplefilter("always", DeprecationWarning)

    @patch('warnings.warn')
    def test_default_parameters(self, mock_warn):
        # 测试默认参数
        module_deprecated()
        mock_warn.assert_called_once_with(
            "Module: msit will be deprecated in version 8.2.0. Please use msprobe instead.",
            DeprecationWarning,
            stacklevel=2
        )

    @patch('warnings.warn')
    def test_custom_parameters(self, mock_warn):
        # 测试自定义参数
        module_deprecated(module_name="old_module", version="9.0", new_tool_name="new_tool")
        mock_warn.assert_called_once_with(
            "Module: old_module will be deprecated in version 9.0. Please use new_tool instead.",
            DeprecationWarning,
            stacklevel=2
        )
