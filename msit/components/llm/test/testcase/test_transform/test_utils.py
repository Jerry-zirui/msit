import pytest
import os
import string
from unittest.mock import patch, MagicMock
from msit_llm.transform.float_atb_to_quant_atb.utils import (
    print_spelling,
    print_update_info,
    check_libclang_so,
    get_args_and_options,
    filter_chinese_char,
    update_contents,
    CODE_CHAR,
)

# Mock logger to capture log messages
class MockLogger:
    def __init__(self):
        self.messages = []

    def debug(self, message):
        self.messages.append(("debug", message))

    def info(self, message):
        self.messages.append(("info", message))

    def warning(self, message):
        self.messages.append(("warning", message))

mock_logger = MockLogger()

# Mock the logger module
@pytest.fixture(autouse=True)
def mock_logger_module():
    with patch("msit_llm.common.log.logger", mock_logger):
        yield

# Test print_spelling
def test_print_spelling_given_list_like_object_when_debug_level_then_logs_debug():
    param = MagicMock()
    param.get_children.return_value = [MagicMock(spelling="foo"), MagicMock(spelling="bar")]
    print_spelling(param, "Test info", "debug")
    assert mock_logger.messages == [("debug", "Test info[foo, bar]")]

def test_print_spelling_given_list_like_object_when_info_level_then_logs_info():
    param = MagicMock()
    param.get_children.return_value = [MagicMock(spelling="foo"), MagicMock(spelling="bar")]
    print_spelling(param, "Test info", "info")
    assert mock_logger.messages == [("info", "Test info[foo, bar]")]

def test_print_spelling_given_list_like_object_when_empty_info_then_logs_message():
    param = MagicMock()
    param.get_children.return_value = [MagicMock(spelling="foo"), MagicMock(spelling="bar")]
    print_spelling(param, "", "debug")
    assert mock_logger.messages == [("debug", "[foo, bar]")]

def test_print_spelling_given_non_list_like_object_when_debug_level_then_logs_debug():
    param = [MagicMock(spelling="foo"), MagicMock(spelling="bar")]
    print_spelling(param, "Test info", "debug")
    assert mock_logger.messages == [("debug", "Test info[foo, bar]")]

def test_print_spelling_given_none_param_when_debug_level_then_logs_debug():
    with pytest.raises(AttributeError):
        print_spelling(None, "Test info", "debug")

# Test print_update_info
def test_print_update_info_given_all_params_when_cur_id_none_then_logs_debug():
    print_update_info("contents", 0, 10)
    assert mock_logger.messages == [("debug", "Current update: insert_start: 0, insert_end: 10, insert_contents: contents")]

def test_print_update_info_given_all_params_when_cur_id_provided_then_logs_debug():
    print_update_info("contents", 0, 10, 1)
    assert mock_logger.messages == [("debug", "Current update: insert_start: 0, insert_end: 10, insert_contents: contents, cur_id: 1")]

def test_print_update_info_given_empty_contents_when_cur_id_none_then_logs_debug():
    print_update_info("", 0, 0)
    assert mock_logger.messages == [("debug", "Current update: insert_start: 0, insert_end: 0, insert_contents: ")]

# Test check_libclang_so
def test_check_libclang_so_given_libclang_so_exists_when_called_then_sets_library_file():
    with patch("os.path.exists", return_value=True), patch("clang.cindex.Config.set_library_file") as mock_set_library_file:
        check_libclang_so()
        mock_set_library_file.assert_called_once()

def test_check_libclang_so_given_libclang_so_not_exists_when_called_then_logs_warning():
    with patch("os.path.exists", return_value=False):
        check_libclang_so()
        assert mock_logger.messages == [("warning", "libclang so: /path/to/libclang.so not found, may meet error lately.")]

# Test get_args_and_options
def test_get_args_and_options_given_all_env_vars_set_when_called_then_returns_args_and_options():
    with patch.dict(os.environ, {"ATB_HOME_PATH": "/atb", "ASCEND_TOOLKIT_HOME": "/ascend", "ATB_SPEED_HOME_PATH": "/speed"}):
        args, options = get_args_and_options()
        assert args == ["-fsyntax-only", "-I /atb/include", "-I /ascend/aarch64-linux/include", "-I /speed", "-I /speed/core/include", "-I /speed/3rdparty/nlohmannJson/include"]
        assert options == 1  # Assuming PARSE_DETAILED_PROCESSING_RECORD is 1

def test_get_args_and_options_given_some_env_vars_not_set_when_called_then_returns_args_and_options():
    with patch.dict(os.environ, {"ATB_HOME_PATH": "", "ASCEND_TOOLKIT_HOME": "/ascend", "ATB_SPEED_HOME_PATH": "/speed"}):
        args, options = get_args_and_options()
        assert args == ["-fsyntax-only", "-I ", "-I /ascend/aarch64-linux/include", "-I /speed", "-I /speed/core/include", "-I /speed/3rdparty/nlohmannJson/include"]
        assert options == 1  # Assuming PARSE_DETAILED_PROCESSING_RECORD is 1

# Test filter_chinese_char
def test_filter_chinese_char_given_ascii_contents_when_called_then_returns_filtered_contents():
    contents = "abc123"
    assert filter_chinese_char(contents) == "abc123"

def test_filter_chinese_char_given_chinese_contents_when_called_then_returns_filtered_contents():
    contents = "你好世界"
    assert filter_chinese_char(contents) == ""

def test_filter_chinese_char_given_mixed_contents_when_called_then_returns_filtered_contents():
    contents = "你好abc世界"
    assert filter_chinese_char(contents) == "abc"

def test_filter_chinese_char_given_empty_contents_when_called_then_returns_filtered_contents():
    contents = ""
    assert filter_chinese_char(contents) == ""

# Test update_contents
def test_update_contents_given_valid_updates_when_called_then_returns_updated_contents():
    contents = "abcdef"
    updates = [(0, 0, "123"), (3, 3, "456")]
    assert update_contents(contents, updates) == "123abc456def"

def test_update_contents_given_empty_updates_when_called_then_returns_original_contents():
    contents = "abcdef"
    updates = []
    assert update_contents(contents, updates) == "abcdef"

def test_update_contents_given_overlapping_updates_when_called_then_returns_updated_contents():
    contents = "abcdef"
    updates = [(0, 3, "123"), (1, 4, "456")]
    assert update_contents(contents, updates) == "1456def"

def test_update_contents_given_updates_beyond_contents_when_called_then_returns_updated_contents():
    contents = "abcdef"
    updates = [(0, 10, "123")]
    assert update_contents(contents, updates) == "123"

def test_update_contents_given_negative_indices_when_called_then_raises_error():
    contents = "abcdef"
    updates = [(-1, 3, "123")]
    with pytest.raises(IndexError):
        update_contents(contents, updates)
