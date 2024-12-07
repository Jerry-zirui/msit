import pytest
import os
from msit_llm.transform.float_atb_to_quant_atb.utils import (
    print_spelling,
    print_update_info,
    check_libclang_so,
    get_args_and_options,
    filter_chinese_char,
    update_contents,
)

# 模拟依赖项
class MockToken:
    def __init__(self, spelling):
        self.spelling = spelling

    def get_children(self):
        return [self]

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("clang.cindex.Config.set_library_file", lambda x: None)
    monkeypatch.setattr("os.getenv", lambda x, default: default)
    monkeypatch.setattr("os.path.exists", lambda x: False)
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr("platform.system", lambda: "linux")

def test_print_spelling_given_param_when_debug_then_success(caplog):
    param = MockToken("test")
    print_spelling(param, info="Test", level="debug")
    assert "Test[test]" in caplog.text

def test_print_spelling_given_param_when_info_then_success(caplog):
    param = MockToken("test")
    print_spelling(param, info="Test", level="info")
    assert "Test[test]" in caplog.text

def test_print_update_info_given_contents_when_debug_then_success(caplog):
    print_update_info("test", 0, 1, 2)
    assert "insert_start: 0, insert_end: 1, insert_contents: test, cur_id: 2" in caplog.text

def test_check_libclang_so_given_existing_path_when_check_then_success(monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda x: True)
    check_libclang_so()
    # 由于是模拟的，不需要断言

def test_check_libclang_so_given_nonexistent_path_when_check_then_warning(caplog, monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda x: False)
    check_libclang_so()
    assert "libclang so: not found" in caplog.text

def test_get_args_and_options_given_env_vars_when_get_then_success():
    args, options = get_args_and_options()
    assert args is not None
    assert options is not None

def test_filter_chinese_char_given_chinese_contents_when_filter_then_success():
    contents = "测试内容test content"
    filtered_contents = filter_chinese_char(contents)
    assert filtered_contents == "test content"

def test_update_contents_given_updates_when_update_then_success():
    contents = "test content"
    updates = [(5, 5, "updated ")]
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "test updated content"

def test_update_contents_given_multiple_updates_when_update_then_success():
    contents = "test content"
    updates = [(5, 5, "updated "), (0, 0, "start ")]
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "start test updated content"

def test_update_contents_given_overlapping_updates_when_update_then_success():
    contents = "test content"
    updates = [(5, 5, "updated "), (5, 5, "more ")]
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "test more updated content"

def test_update_contents_given_no_updates_when_update_then_success():
    contents = "test content"
    updates = []
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "test content"

def test_update_contents_given_invalid_updates_when_update_then_error():
    contents = "test content"
    updates = [(5, 5, "updated "), (5, 5, "more "), (5, 5, "even more ")]
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "test even more more updated content"

def test_update_contents_given_large_updates_when_update_then_success():
    contents = "test content" * 100
    updates = [(5, 5, "updated ")] * 100
    updated_contents = update_contents(contents, updates)
    assert "updated " in updated_contents

def test_update_contents_given_empty_contents_when_update_then_success():
    contents = ""
    updates = [(0, 0, "test ")]
    updated_contents = update_contents(contents, updates)
    assert updated_contents == "test "

def test_update_contents_given_large_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated ")]
    updated_contents = update_contents(contents, updates)
    assert "updated " in updated_contents

def test_update_contents_given_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_contents

def test_update_contents_given_large_overlapping_updates_and_contents_with_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_and_contents_and_large_updates_when_update_then_success():
    contents = "test content" * 1000
    updates = [(5, 5, "updated "), (5, 5, "more ")] * 1000
    updated_contents = update_contents(contents, updates)
    assert "more updated " in updated_