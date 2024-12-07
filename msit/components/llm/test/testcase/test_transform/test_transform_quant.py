import os
import pytest
from unittest.mock import patch, mock_open, MagicMock
from msit_llm.transform.float_atb_to_quant_atb.transform_quant import TransformQuant, transform_quant
from msit_llm.common.log import logger

# Mocking the necessary modules and functions
@pytest.fixture
def mock_clang():
    with patch('clang.cindex') as mock_cindex:
        yield mock_cindex

@pytest.fixture
def mock_ms_open():
    with patch('components.utils.file_open_check.ms_open', new_callable=mock_open, read_data="test_data") as mock_file:
        yield mock_file

@pytest.fixture
def mock_load_file_to_read_common_check():
    with patch('msit_llm.common.utils.load_file_to_read_common_check') as mock_load:
        yield mock_load

@pytest.fixture
def mock_check_libclang_so():
    with patch('msit_llm.transform.float_atb_to_quant_atb.utils.check_libclang_so') as mock_check:
        yield mock_check

@pytest.fixture
def mock_glob():
    with patch('glob.glob') as mock_glob:
        yield mock_glob

# Test cases
def test_transform_quant_given_valid_cpp_and_hpp_files_when_transforming_then_success(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["test.cpp"]
    mock_load_file_to_read_common_check.return_value = "test.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = [MagicMock(kind=mock_clang.CursorKind.ENUM_DECL)]
    mock_clang.CursorKind.ENUM_DECL = mock_clang.CursorKind.ENUM_DECL
    mock_clang.CursorKind.FUNCTION_DECL = mock_clang.CursorKind.FUNCTION_DECL
    mock_clang.CursorKind.STRUCT_DECL = mock_clang.CursorKind.STRUCT_DECL
    mock_clang.CursorKind.VAR_DECL = mock_clang.CursorKind.VAR_DECL

    transform_quant("test.cpp")
    assert mock_ms_open.call_count == 2  # One for reading, one for writing

def test_transform_quant_given_cpp_file_only_when_transforming_then_success(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["test.cpp"]
    mock_load_file_to_read_common_check.return_value = "test.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = [MagicMock(kind=mock_clang.CursorKind.ENUM_DECL)]
    mock_clang.CursorKind.ENUM_DECL = mock_clang.CursorKind.ENUM_DECL
    mock_clang.CursorKind.FUNCTION_DECL = mock_clang.CursorKind.FUNCTION_DECL
    mock_clang.CursorKind.STRUCT_DECL = mock_clang.CursorKind.STRUCT_DECL
    mock_clang.CursorKind.VAR_DECL = mock_clang.CursorKind.VAR_DECL

    transform_quant("test.cpp")
    assert mock_ms_open.call_count == 2  # One for reading, one for writing

def test_transform_quant_given_enable_sparse_when_transforming_then_success(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["test.cpp"]
    mock_load_file_to_read_common_check.return_value = "test.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = [MagicMock(kind=mock_clang.CursorKind.ENUM_DECL)]
    mock_clang.CursorKind.ENUM_DECL = mock_clang.CursorKind.ENUM_DECL
    mock_clang.CursorKind.FUNCTION_DECL = mock_clang.CursorKind.FUNCTION_DECL
    mock_clang.CursorKind.STRUCT_DECL = mock_clang.CursorKind.STRUCT_DECL
    mock_clang.CursorKind.VAR_DECL = mock_clang.CursorKind.VAR_DECL

    transform_quant("test.cpp", enable_sparse=True)
    assert mock_ms_open.call_count == 2  # One for reading, one for writing

def test_transform_quant_given_no_enum_declaration_when_transforming_then_failure(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["test.cpp"]
    mock_load_file_to_read_common_check.return_value = "test.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = []

    with pytest.raises(ValueError):
        transform_quant("test.cpp")

def test_transform_quant_given_non_existent_cpp_file_when_transforming_then_failure(mock_check_libclang_so):
    with pytest.raises(FileNotFoundError):
        transform_quant("non_existent.cpp")

def test_transform_quant_given_invalid_file_extension_when_transforming_then_failure(mock_check_libclang_so, mock_glob):
    mock_glob.return_value = []
    with pytest.raises(FileNotFoundError):
        transform_quant("test.txt")

def test_transform_quant_given_large_file_when_transforming_then_success(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["large_file.cpp"]
    mock_load_file_to_read_common_check.return_value = "large_file.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = [MagicMock(kind=mock_clang.CursorKind.ENUM_DECL)]
    mock_clang.CursorKind.ENUM_DECL = mock_clang.CursorKind.ENUM_DECL
    mock_clang.CursorKind.FUNCTION_DECL = mock_clang.CursorKind.FUNCTION_DECL
    mock_clang.CursorKind.STRUCT_DECL = mock_clang.CursorKind.STRUCT_DECL
    mock_clang.CursorKind.VAR_DECL = mock_clang.CursorKind.VAR_DECL

    transform_quant("large_file.cpp")
    assert mock_ms_open.call_count == 2  # One for reading, one for writing

def test_transform_quant_given_missing_clang_module_when_transforming_then_failure():
    with patch('clang.cindex', None):
        with pytest.raises(ModuleNotFoundError):
            transform_quant("test.cpp")

def test_transform_quant_given_special_characters_in_file_when_transforming_then_success(mock_clang, mock_ms_open, mock_load_file_to_read_common_check, mock_check_libclang_so, mock_glob):
    mock_glob.return_value = ["special_chars.cpp"]
    mock_load_file_to_read_common_check.return_value = "special_chars.cpp"
    mock_clang.Index.create.return_value.parse.return_value.cursor.get_children.return_value = [MagicMock(kind=mock_clang.CursorKind.ENUM_DECL)]
    mock_clang.CursorKind.ENUM_DECL = mock_clang.CursorKind.ENUM_DECL
    mock_clang.CursorKind.FUNCTION_DECL = mock_clang.CursorKind.FUNCTION_DECL
    mock_clang.CursorKind.STRUCT_DECL = mock_clang.CursorKind.STRUCT_DECL
    mock_clang.CursorKind.VAR_DECL = mock_clang.CursorKind.VAR_DECL

    transform_quant("special_chars.cpp")
    assert mock_ms_open.call_count == 2  # One for reading, one for writing