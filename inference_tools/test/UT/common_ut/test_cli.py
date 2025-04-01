import unittest
from unittest.mock import MagicMock, patch
from argparse import Namespace

from msit.common.cli import MainCommand
from msit.utils.constants import DumpConst, MsgConst
from msit.utils.exceptions import MsitException


class TestMainCommand(unittest.TestCase):
    
    def setUp(self):
        self.main_command = MainCommand()
    
    @patch("msit.core.probe.service.dump.ServiceStatistics")
    @patch("msit.common.cli.Service.get")
    def test_execute_valid_command(self, mock_service_get, mock_service_statistics):
        mock_service_instance = MagicMock()
        mock_service_statistics.return_value = mock_service_instance
        mock_service_get.return_value = mock_service_statistics
        
        args = Namespace(L2command="PROBE", L3command="DUMP", task="STATISTICS", log_level="INFO")
        with patch("msit.common.cli.logger.set_level") as mock_set_level:
            self.main_command.execute(args)
        mock_set_level.assert_called_once_with("INFO")
        mock_service_get.assert_called_once_with(DumpConst.STATISTICS)
        mock_service_instance.run_cli.assert_called_once()

    @patch("msit.common.cli.Service.get", return_value=None)
    def test_execute_invalid_command(self, mock_service_get):
        args = Namespace(L2command="INVALID", L3command="COMMAND", task="UNKNOWN", log_level="DEBUG")
        
        with patch("msit.common.cli.logger.set_level") as mock_set_level, self.assertRaises(MsitException) as context:
            self.main_command.execute(args)
        self.assertIn("Unsupported command key", str(context.exception))
        mock_set_level.assert_called_once_with("DEBUG")
        mock_service_get.assert_not_called()
    
    @patch("msit.common.cli.ArgumentParser.parse_args")
    def test_parse_args(self, mock_parse_args):
        mock_parse_args.return_value = "parsed_args"
        result = self.main_command.parse_args()
        self.assertEqual(result, "parsed_args")
        mock_parse_args.assert_called_once()
