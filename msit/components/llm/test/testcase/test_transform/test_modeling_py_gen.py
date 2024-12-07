import pytest
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.modeling_py_gen import modeling_py_gen

# Mock the necessary modules and functions
@pytest.fixture
def mock_modules():
    with patch('msit_llm.transform.torch_to_float_atb.modeling_py_templates') as mock_templates, \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_name') as mock_init_save_name, \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_dir') as mock_init_save_dir, \
         patch('msit_llm.transform.utils.write_file') as mock_write_file, \
         patch('components.utils.install.get_public_url') as mock_get_public_url, \
         patch('time.localtime') as mock_localtime:
        mock_localtime.return_value.tm_year = 2023
        mock_get_public_url.return_value = 'https://example.com/licenses'
        yield mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file

def test_modeling_py_gen_given_complete_parsed_model_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'mlp_sep': ['gate_proj', 'up_proj'], 'qkv_sep': ['q_proj', 'k_proj', 'v_proj'], 'word_embeddings_layernorm': 'word_norm'}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_minimal_parsed_model_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test'}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_mlp_sep_with_two_elements_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'mlp_sep': ['gate_proj', 'up_proj']}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_qkv_sep_with_three_elements_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'qkv_sep': ['q_proj', 'k_proj', 'v_proj']}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_empty_mlp_sep_and_qkv_sep_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'mlp_sep': [], 'qkv_sep': []}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_word_embeddings_layernorm_provided_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'word_embeddings_layernorm': 'word_norm'}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_word_embeddings_layernorm_none_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'word_embeddings_layernorm': None}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_custom_save_name_and_dir_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'custom_name.py'
    mock_init_save_dir.return_value = 'custom_dir'
    parsed_model = {'weight_names': {'model_name': 'test'}}
    save_path, content = modeling_py_gen(parsed_model, save_name='custom_name', save_dir='custom_dir')
    assert save_path == 'custom_dir/custom_name.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('custom_dir/custom_name.py', content)

def test_modeling_py_gen_given_missing_weight_names_when_called_then_raises_key_error(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    parsed_model = {}
    with pytest.raises(KeyError):
        modeling_py_gen(parsed_model)

def test_modeling_py_gen_given_missing_model_name_when_called_then_raises_key_error(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    parsed_model = {'weight_names': {}}
    with pytest.raises(KeyError):
        modeling_py_gen(parsed_model)

def test_modeling_py_gen_given_invalid_mlp_sep_length_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'mlp_sep': ['gate_proj']}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_invalid_qkv_sep_length_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_test.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': 'test', 'qkv_sep': ['q_proj', 'k_proj']}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_test.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_test.py', content)

def test_modeling_py_gen_given_empty_model_name_when_called_then_returns_save_path_and_content(mock_modules):
    mock_templates, mock_init_save_name, mock_init_save_dir, mock_write_file = mock_modules
    mock_init_save_name.return_value = 'modeling_.py'
    mock_init_save_dir.return_value = 'test_dir'
    parsed_model = {'weight_names': {'model_name': ''}}
    save_path, content = modeling_py_gen(parsed_model)
    assert save_path == 'test_dir/modeling_.py'
    assert content.startswith('Copyright (c) 2023')
    mock_write_file.assert_called_once_with('test_dir/modeling_.py', content)