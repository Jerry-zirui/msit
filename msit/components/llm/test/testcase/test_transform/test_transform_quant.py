import pytest
import os
from pathlib import Path
from msit_llm.transform.float_atb_to_quant_atb.transform_quant import TransformQuant
from msit_llm.transform.float_atb_to_quant_atb.utils import check_libclang_so
from msit_llm.common.log import logger

# 模拟依赖项
class MockCursor:
    def __init__(self, kind, spelling=None, children=None, is_definition=False):
        self.kind = kind
        self.spelling = spelling
        self.children = children or []
        self.is_definition = is_definition

    def get_children(self):
        return self.children

    def get_arguments(self):
        return self.children

class MockIndex:
    def create(self, excludeDecls=True):
        return self

    def parse(self, temp_file, args=None, unsaved_files=None):
        return MockCursor(kind=None)

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("clang.cindex.CursorKind", MockCursor)
    monkeypatch.setattr("clang.cindex.Index", MockIndex())
    monkeypatch.setattr("msit_llm.common.utils.load_file_to_read_common_check", lambda x: x)
    monkeypatch.setattr("components.utils.file_open_check.ms_open", lambda x, mode, max_size: open(x, mode))

def test_transform_quant_given_valid_cpp_file_path_when_init_then_success():
    cpp_file_path = "test.cpp"
    transform_quant = TransformQuant(cpp_file_path)
    assert transform_quant is not None
    assert transform_quant.cpp_file_path == cpp_file_path

def test_transform_quant_given_invalid_cpp_file_path_when_init_then_error():
    with pytest.raises(FileNotFoundError):
        TransformQuant("invalid.cpp")

def test_transform_quant_given_valid_cpp_file_path_when_call_then_success(tmp_path):
    cpp_file_path = tmp_path / "test.cpp"
    cpp_file_path.write_text("enum { IN_QKV };")
    transform_quant = TransformQuant(str(cpp_file_path))
    target_cpp_file_path, target_hpp_file_path = transform_quant()
    assert target_cpp_file_path.startswith(str(tmp_path))
    assert target_hpp_file_path.startswith(str(tmp_path))

def test_transform_quant_given_enable_sparse_true_when_call_then_success(tmp_path):
    cpp_file_path = tmp_path / "test.cpp"
    cpp_file_path.write_text("enum { IN_QKV };")
    transform_quant = TransformQuant(str(cpp_file_path), enable_sparse=True)
    target_cpp_file_path, target_hpp_file_path = transform_quant()
    assert "sparse_quant_" in target_cpp_file_path
    assert "sparse_quant_" in target_hpp_file_path

def test_transform_quant_given_valid_cpp_file_path_when_parse_file_as_cursor_then_success():
    cpp_file_path = "test.cpp"
    cursor, contents = TransformQuant.parse_file_as_cursor(cpp_file_path)
    assert cursor is not None
    assert contents is not None

def test_transform_quant_given_invalid_cpp_file_path_when_parse_file_as_cursor_then_error():
    with pytest.raises(FileNotFoundError):
        TransformQuant.parse_file_as_cursor("invalid.cpp")

def test_transform_quant_given_valid_cpp_file_path_when_to_quant_file_path_then_success():
    cpp_file_path = "test.cpp"
    quant_file_path = TransformQuant.to_quant_file_path(cpp_file_path)
    assert quant_file_path.startswith("quant_")

def test_transform_quant_given_valid_cpp_file_path_when_write_to_file_then_success(tmp_path):
    file_path = tmp_path / "test.cpp"
    contents = "test content"
    TransformQuant.write_to_file(str(file_path), contents)
    assert file_path.read_text() == contents

def test_transform_quant_given_valid_cpp_file_path_when_is_in_tensor_count_then_success():
    assert TransformQuant.is_in_tensor_count("IN_QKV_COUNT")
    assert not TransformQuant.is_in_tensor_count("IN_QKV")

def test_transform_quant_given_valid_cpp_file_path_when_get_in_tensor_added_then_success():
    enum_cursor = MockCursor(kind=None, children=[MockCursor(kind=None, spelling="IN_QKV")])
    transform_quant = TransformQuant("test.cpp")
    in_tensor_added = transform_quant.get_in_tensor_added(enum_cursor)
    assert in_tensor_added is not None

def test_transform_quant_given_valid_cpp_file_path_when_update_in_tensor_added_enum_then_success():
    enum_cursor = MockCursor(kind=None, children=[MockCursor(kind=None, spelling="IN_QKV")])
    transform_quant = TransformQuant("test.cpp")
    contents = "enum { IN_QKV };"
    insert_contents, insert_start, insert_end = transform_quant.update_in_tensor_added_enum(enum_cursor, contents)
    assert insert_contents is not None

def test_transform_quant_given_valid_cpp_file_path_when_update_in_tensor_count_then_success():
    cursor = MockCursor(kind=None, spelling="IN_QKV_COUNT")
    transform_quant = TransformQuant("test.cpp")
    contents = "IN_QKV_COUNT = 1;"
    insert_contents, insert_start, insert_end = transform_quant.update_in_tensor_count(cursor, contents)
    assert insert_contents is not None

def test_transform_quant_given_valid_cpp_file_path_when_update_from_json_then_success():
    cursor = MockCursor(kind=None, children=[MockCursor(kind=None, spelling="json_param"), MockCursor(kind=None, spelling="in_param")])
    transform_quant = TransformQuant("test.cpp")
    contents = "void from_json(const json& json_param, Param& in_param);"
    insert_contents, insert_start, insert_end = transform_quant.update_from_json(cursor, contents)
    assert insert_contents is not None

def test_transform_quant_given_valid_cpp_file_path_when_update_param_struct_then_success():
    cursor = MockCursor(kind=None)
    transform_quant = TransformQuant("test.cpp")
    contents = "struct Param {};"
    insert_contents, insert_start, insert_end = transform_quant.update_param_struct(cursor, contents)
    assert insert_contents is not None

def test_transform_quant_given_valid_cpp_file_path_when_is_layer_function_then_success():
    cursor = MockCursor(kind=None, spelling="layer_function", is_definition=True, children=[MockCursor(kind=None, spelling="atb::Operation")])
    transform_quant = TransformQuant("test.cpp")
    assert transform_quant.is_layer_function(cursor)

def test_transform_quant_given_valid_cpp_file_path_when_do_transform_quant_then_success():
    transform_quant = TransformQuant("test.cpp")
    contents = transform_quant.do_transform_quant(is_cpp=True)
    assert contents is not None

def test_transform_quant_given_valid_source_path_when_transform_quant_then_success(tmp_path):
    source_path = tmp_path / "test.cpp"
    source_path.write_text("enum { IN_QKV };")
    transform_quant(str(source_path))
    assert (tmp_path / "quant_test.cpp").exists()

def test_transform_quant_given_invalid_source_path_when_transform_quant_then_error():
    with pytest.raises(FileNotFoundError):
        transform_quant("invalid_path")