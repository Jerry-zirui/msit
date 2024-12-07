import os
import string

from unittest.mock import patch, MagicMock
import pytest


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

# Test check_libclang_so
def test_check_libclang_so_given_libclang_so_exists_when_called_then_sets_library_file():
    with patch("os.path.exists", return_value=True), patch("clang.cindex.Config.set_library_file") as mock_set_library_file:
        check_libclang_so()
        mock_set_library_file.assert_called_once()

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

def test_update_contents_given_updates_beyond_contents_when_called_then_returns_updated_contents():
    contents = "abcdef"
    updates = [(0, 10, "123")]
    assert update_contents(contents, updates) == "123"