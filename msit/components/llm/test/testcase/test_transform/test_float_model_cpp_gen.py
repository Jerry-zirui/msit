import pytest
import os
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.float_model_cpp_gen import float_model_cpp_gen

# Mocking the external dependencies
@pytest.fixture
def mock_dependencies():
    with patch('msit_llm.transform.torch_to_float_atb.float_model_cpp_templates') as mock_templates, \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_name') as mock_init_save_name, \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_dir') as mock_init_save_dir, \
         patch('msit_llm.transform.utils.write_file') as mock_write_file, \
         patch('components.utils.install.get_public_url') as mock_get_public_url, \
         patch('time.localtime') as mock_localtime:
        mock_localtime.return_value.tm_year = 2023
        mock_get_public_url.return_value = 'http://example.com/licenses'
        mock_init_save_name.return_value = 'mock_save_name'
        mock_init_save_dir.return_value = 'mock_save_dir'
        mock_write_file.return_value = None
        yield mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url

# Test cases
def test_float_model_cpp_gen_given_valid_parsed_model_when_default_params_then_success(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    parsed_model = {"name": "model"}
    save_path, rr = float_model_cpp_gen(parsed_model)
    assert save_path == os.path.join('mock_save_dir', 'mock_save_name.cpp')
    assert rr.startswith(mock_templates.COPYRIGHT_HEADER.format(year=2023, licenses_url='http://example.com/licenses'))

def test_float_model_cpp_gen_given_valid_parsed_model_when_save_name_provided_then_success(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    parsed_model = {"name": "model"}
    save_path, rr = float_model_cpp_gen(parsed_model, save_name="custom_name")
    assert save_path == os.path.join('mock_save_dir', 'custom_name.cpp')
    assert rr.startswith(mock_templates.COPYRIGHT_HEADER.format(year=2023, licenses_url='http://example.com/licenses'))

def test_float_model_cpp_gen_given_valid_parsed_model_when_save_dir_provided_then_success(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    parsed_model = {"name": "model"}
    save_path, rr = float_model_cpp_gen(parsed_model, save_dir="custom_dir")
    assert save_path == os.path.join('custom_dir', 'mock_save_name.cpp')
    assert rr.startswith(mock_templates.COPYRIGHT_HEADER.format(year=2023, licenses_url='http://example.com/licenses'))

def test_float_model_cpp_gen_given_valid_parsed_model_when_both_save_name_and_save_dir_provided_then_success(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    parsed_model = {"name": "model"}
    save_path, rr = float_model_cpp_gen(parsed_model, save_name="custom_name", save_dir="custom_dir")
    assert save_path == os.path.join('custom_dir', 'custom_name.cpp')
    assert rr.startswith(mock_templates.COPYRIGHT_HEADER.format(year=2023, licenses_url='http://example.com/licenses'))

def test_float_model_cpp_gen_given_parsed_model_without_name_when_default_params_then_success(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    parsed_model = {}
    save_path, rr = float_model_cpp_gen(parsed_model)
    assert save_path == os.path.join('mock_save_dir', 'mock_save_name.cpp')
    assert rr.startswith(mock_templates.COPYRIGHT_HEADER.format(year=2023, licenses_url='http://example.com/licenses'))

def test_float_model_cpp_gen_given_parsed_model_is_none_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    with pytest.raises(AttributeError):
        float_model_cpp_gen(None)

def test_float_model_cpp_gen_given_parsed_model_is_not_dict_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    with pytest.raises(AttributeError):
        float_model_cpp_gen("not_a_dict")

def test_float_model_cpp_gen_given_invalid_save_name_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    with pytest.raises(ValueError):
        float_model_cpp_gen({"name": "model"}, save_name="invalid/name")

def test_float_model_cpp_gen_given_invalid_save_dir_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    with pytest.raises(ValueError):
        float_model_cpp_gen({"name": "model"}, save_dir="invalid/dir")

def test_float_model_cpp_gen_given_get_public_url_raises_key_error_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    mock_get_public_url.side_effect = KeyError("Key not found")
    with pytest.raises(KeyError):
        float_model_cpp_gen({"name": "model"})

def test_float_model_cpp_gen_given_write_file_raises_io_error_when_default_params_then_fail(mock_dependencies):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file, mock_get_public_url = mock_dependencies
    mock_write_file.side_effect = IOError("File write error")
    with pytest.raises(IOError):
        float_model_cpp_gen({"name": "model"})