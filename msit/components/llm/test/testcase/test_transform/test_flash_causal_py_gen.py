   import pytest
import os
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.flash_causal_py_gen import flash_causal_py_gen, match
from msit_llm.transform.utils import write_file
from msit_llm.transform.torch_to_float_atb import utils

# Mocking the templates module to avoid external dependencies
class MockTemplates:
    COPYRIGHT_FORMATER = "Copyright {year} {licenses_url}"
    IMPORT_FORMATER = "import {model_name_lower} as {model_name_capital}"
    ACL_INPUTS_CODE_BLOCK = "ACL Inputs: {acl_inputs_name}, Input IDs: {input_ids}, Embedding: {input_embedding}"
    CLASS_FLASH_CAUSAL_LM_FORMATER = "class {model_name_capital}FlashCausalLM: {acl_inputs_code_block}"

# Mocking the get_public_url function
def mock_get_public_url(arg):
    return "https://example.com/licenses"

# Mocking the write_file function
def mock_write_file(path, content):
    pass

@pytest.fixture
def mock_dependencies():
    with patch('msit_llm.transform.torch_to_float_atb.flash_causal_py_gen.templates', MockTemplates), \
         patch('msit_llm.transform.torch_to_float_atb.flash_causal_py_gen.get_public_url', mock_get_public_url), \
         patch('msit_llm.transform.utils.write_file', mock_write_file):
        yield

def test_match_given_keyword_lists_when_all_keywords_match_then_return_name():
    # Test when all keywords match
    keyword_lists = [["INPUT", "ID"]]
    acl_inputs_name = ["input_ids", "other_input"]
    assert match(keyword_lists, acl_inputs_name) == "input_ids"

def test_match_given_keyword_lists_when_no_keywords_match_then_return_placeholder():
    # Test when no keywords match
    keyword_lists = [["OUTPUT", "ID"]]
    acl_inputs_name = ["input_ids", "other_input"]
    assert match(keyword_lists, acl_inputs_name) == 'PLACEHOLDER'

def test_flash_causal_py_gen_given_normal_parsed_model_when_default_params_then_return_save_path_and_content(mock_dependencies):
    # Test normal operation with default parameters
    parsed_model = {
        'weight_names': {'model_name': 'test_model', 'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': ['input_ids', 'input_embedding']
    }
    save_path, content = flash_causal_py_gen(parsed_model)
    assert save_path == os.path.join(utils.init_save_dir('test_model', sub_dir="."), "flash_causal_test_model.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_missing_weight_names_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test when weight_names is missing
    parsed_model = {'acl_inputs_name': ['input_ids', 'input_embedding']}
    save_path, content = flash_causal_py_gen(parsed_model)
    assert save_path == os.path.join(utils.init_save_dir('', sub_dir="."), "flash_causal_.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_empty_acl_inputs_name_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test when acl_inputs_name is empty
    parsed_model = {
        'weight_names': {'model_name': 'test_model', 'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': []
    }
    save_path, content = flash_causal_py_gen(parsed_model)
    assert save_path == os.path.join(utils.init_save_dir('test_model', sub_dir="."), "flash_causal_test_model.py")
    assert "ACL Inputs: []" in content

def test_flash_causal_py_gen_given_custom_save_name_and_dir_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test with custom save_name and save_dir
    parsed_model = {
        'weight_names': {'model_name': 'test_model', 'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': ['input_ids', 'input_embedding']
    }
    save_path, content = flash_causal_py_gen(parsed_model, save_name="custom_name.py", save_dir="/custom/dir")
    assert save_path == os.path.join("/custom/dir", "custom_name.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_none_parsed_model_when_called_then_raise_exception(mock_dependencies):
    # Test when parsed_model is None
    with pytest.raises(AttributeError):
        flash_causal_py_gen(None)

def test_flash_causal_py_gen_given_empty_parsed_model_when_called_then_return_save_path_and_content(mock_dependencies):
    # Test when parsed_model is an empty dictionary
    save_path, content = flash_causal_py_gen({})
    assert save_path == os.path.join(utils.init_save_dir('', sub_dir="."), "flash_causal_.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_non_string_values_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test when parsed_model contains non-string values
    parsed_model = {
        'weight_names': {'model_name': 123, 'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': [1, 2, 3]
    }
    save_path, content = flash_causal_py_gen(parsed_model)
    assert save_path == os.path.join(utils.init_save_dir('123', sub_dir="."), "flash_causal_123.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_invalid_save_name_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test with invalid save_name
    parsed_model = {
        'weight_names': {'model_name': 'test_model', 'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': ['input_ids', 'input_embedding']
    }
    save_path, content = flash_causal_py_gen(parsed_model, save_name="invalid/name.py")
    assert save_path == os.path.join(utils.init_save_dir('test_model', sub_dir="."), "invalid_name.py")
    assert "Copyright" in content

def test_flash_causal_py_gen_given_nested_missing_keys_when_parsed_model_then_return_save_path_and_content(mock_dependencies):
    # Test when nested keys are missing
    parsed_model = {
        'weight_names': {'model_prefix': 'prefix', 'lmhead': 'lmhead', 'model_name_in_atb_framework': 'test_model', 'qkv_sep': 'qkv', 'mlp_sep': 'mlp'},
        'acl_inputs_name': ['input_ids', 'input_embedding']
    }
    save_path, content = flash_causal_py_gen(parsed_model)
    assert save_path == os.path.join(utils.init_save_dir('', sub_dir="."), "flash_causal_.py")
    assert "Copyright" in content