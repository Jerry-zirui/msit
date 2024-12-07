import pytest
import os
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.router_py_gen import router_py_gen

# Mocking the external dependencies
@pytest.fixture
def mock_templates():
    with patch('msit_llm.transform.torch_to_float_atb.router_py_gen.templates') as mock_templates:
        yield mock_templates

@pytest.fixture
def mock_utils():
    with patch('msit_llm.transform.torch_to_float_atb.router_py_gen.utils') as mock_utils:
        yield mock_utils

@pytest.fixture
def mock_write_file():
    with patch('msit_llm.transform.torch_to_float_atb.router_py_gen.write_file') as mock_write_file:
        yield mock_write_file

@pytest.fixture
def mock_get_public_url():
    with patch('msit_llm.transform.torch_to_float_atb.router_py_gen.get_public_url') as mock_get_public_url:
        mock_get_public_url.return_value = 'http://example.com/licenses'
        yield mock_get_public_url

# Test cases
def test_router_py_gen_given_default_params_when_normal_operation_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    expected_save_path = os.path.join('.', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_custom_save_name_when_save_dir_not_provided_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    save_name = 'custom_name.py'
    expected_save_path = os.path.join('.', 'custom_name.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_name=save_name)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('custom_name')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_custom_save_dir_when_save_name_not_provided_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    save_dir = '/custom/dir'
    expected_save_path = os.path.join('/custom/dir', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_dir=save_dir)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='/custom/dir')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_both_custom_save_name_and_dir_when_provided_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    save_name = 'custom_name.py'
    save_dir = '/custom/dir'
    expected_save_path = os.path.join('/custom/dir', 'custom_name.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('custom_name')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='/custom/dir')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_empty_parsed_model_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {}
    expected_save_path = os.path.join('.', 'router_.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='', pe_type=None)
    )
    
    save_path, rr = router_py_gen(parsed_model)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_')
    mock_utils.init_save_dir.assert_called_once_with('', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_none_parsed_model_when_called_then_fail():
    with pytest.raises(AttributeError):
        router_py_gen(None)

def test_router_py_gen_given_none_save_name_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    expected_save_path = os.path.join('.', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_name=None)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_none_save_dir_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    expected_save_path = os.path.join('.', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_dir=None)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_both_none_save_name_and_dir_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}}
    expected_save_path = os.path.join('.', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model, save_name=None, save_dir=None)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_non_string_model_name_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 123, 'pe_type': 'test_pe'}}
    expected_save_path = os.path.join('.', 'router_123.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='123', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_123')
    mock_utils.init_save_dir.assert_called_once_with('123', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)

def test_router_py_gen_given_unexpected_keys_in_parsed_model_when_called_then_success(mock_templates, mock_utils, mock_write_file, mock_get_public_url):
    parsed_model = {'weight_names': {'model_name': 'test_model', 'pe_type': 'test_pe'}, 'unexpected_key': 'value'}
    expected_save_path = os.path.join('.', 'router_test_model.py')
    expected_rr = (
        mock_templates.COPYRIGHT_FORMATER.format(year=2023, licenses_url='http://example.com/licenses') +
        mock_templates.IMPORT_FORMATER.format() +
        mock_templates.CLASS_ROUTER_FORMATER.format(model_name_capital='Test_model', pe_type='test_pe')
    )
    
    save_path, rr = router_py_gen(parsed_model)
    
    assert save_path == expected_save_path
    assert rr == expected_rr
    mock_utils.init_save_name.assert_called_once_with('router_test_model')
    mock_utils.init_save_dir.assert_called_once_with('test_model', sub_dir='.')
    mock_write_file.assert_called_once_with(expected_save_path, expected_rr)