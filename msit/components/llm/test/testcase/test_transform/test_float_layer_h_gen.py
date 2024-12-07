import pytest
import os
import time
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.float_layer_h_gen import float_layer_h_gen
from msit_llm.transform.torch_to_float_atb import utils
from msit_llm.transform.utils import write_file
from components.utils.install import get_public_url

# Mocking external dependencies
@pytest.fixture(autouse=True)
def mock_external_dependencies():
    with patch('msit_llm.transform.torch_to_float_atb.float_layer_h_templates.COPYRIGHT_HEADER', "COPYRIGHT {year} {licenses_url}"), \
         patch('msit_llm.transform.torch_to_float_atb.float_layer_h_templates.INCLUDE_HEADER_FORMATTER', "#include <{model_name_upper}.h>"), \
         patch('msit_llm.transform.torch_to_float_atb.float_layer_h_templates.BASIC_CLASS_FORMATTER', "class {model_name_lower} {{ {STRUCT_PARAM_FORMATTER} {DECODER_LAYER_TENSOR_ID_FORMATTER} }}"), \
         patch('msit_llm.transform.torch_to_float_atb.float_layer_h_templates.STRUCT_PARAM_FORMATTER', "struct_param"), \
         patch('msit_llm.transform.torch_to_float_atb.float_layer_h_templates.DECODER_LAYER_TENSOR_ID_FORMATTER', "decoder_layer_tensor_id"), \
         patch('msit_llm.transform.utils.init_save_name', return_value="decoder_layer"), \
         patch('msit_llm.transform.utils.init_save_dir', return_value="default_dir"), \
         patch('components.utils.install.get_public_url', return_value="http://example.com/licenses"), \
         patch('os.path.join', return_value="default_dir/decoder_layer.h"), \
         patch('msit_llm.transform.utils.write_file') as mock_write_file:
        yield mock_write_file

# Test cases
def test_float_layer_h_gen_given_default_params_when_normal_operation_then_success(mock_external_dependencies):
    parsed_model = {"name": "model"}
    save_path, rr = float_layer_h_gen(parsed_model)
    assert save_path == "default_dir/decoder_layer.h"
    assert "COPYRIGHT" in rr
    assert "#include <MODEL.h>" in rr
    assert "class model { struct_param decoder_layer_tensor_id }" in rr
    mock_external_dependencies.assert_called_once_with("default_dir/decoder_layer.h", rr)

def test_float_layer_h_gen_given_custom_save_name_when_normal_operation_then_success(mock_external_dependencies):
    parsed_model = {"name": "model"}
    save_name = "custom_name"
    save_path, rr = float_layer_h_gen(parsed_model, save_name=save_name)
    assert save_path == "default_dir/custom_name.h"
    assert "COPYRIGHT" in rr
    assert "#include <MODEL.h>" in rr
    assert "class model { struct_param decoder_layer_tensor_id }" in rr
    mock_external_dependencies.assert_called_once_with("default_dir/custom_name.h", rr)

def test_float_layer_h_gen_given_custom_save_dir_when_normal_operation_then_success(mock_external_dependencies):
    parsed_model = {"name": "model"}
    save_dir = "custom_dir"
    save_path, rr = float_layer_h_gen(parsed_model, save_dir=save_dir)
    assert save_path == "custom_dir/decoder_layer.h"
    assert "COPYRIGHT" in rr
    assert "#include <MODEL.h>" in rr
    assert "class model { struct_param decoder_layer_tensor_id }" in rr
    mock_external_dependencies.assert_called_once_with("custom_dir/decoder_layer.h", rr)

def test_float_layer_h_gen_given_no_model_name_when_normal_operation_then_success(mock_external_dependencies):
    parsed_model = {}
    save_path, rr = float_layer_h_gen(parsed_model)
    assert save_path == "default_dir/decoder_layer.h"
    assert "COPYRIGHT" in rr
    assert "#include <MODEL.h>" in rr
    assert "class model { struct_param decoder_layer_tensor_id }" in rr
    mock_external_dependencies.assert_called_once_with("default_dir/decoder_layer.h", rr)

def test_float_layer_h_gen_given_none_parsed_model_when_normal_operation_then_fail():
    with pytest.raises(AttributeError):
        float_layer_h_gen(None)

def test_float_layer_h_gen_given_non_string_save_name_when_normal_operation_then_fail():
    parsed_model = {"name": "model"}
    save_name = 123
    with pytest.raises(TypeError):
        float_layer_h_gen(parsed_model, save_name=save_name)

def test_float_layer_h_gen_given_non_string_save_dir_when_normal_operation_then_fail():
    parsed_model = {"name": "model"}
    save_dir = [1, 2, 3]
    with pytest.raises(TypeError):
        float_layer_h_gen(parsed_model, save_dir=save_dir)

def test_float_layer_h_gen_given_nonexistent_save_dir_when_normal_operation_then_fail():
    parsed_model = {"name": "model"}
    save_dir = "nonexistent_dir"
    with patch('os.path.isdir', return_value=False):
        with pytest.raises(FileNotFoundError):
            float_layer_h_gen(parsed_model, save_dir=save_dir)

def test_float_layer_h_gen_given_save_dir_as_file_when_normal_operation_then_fail():
    parsed_model = {"name": "model"}
    save_dir = "existing_file.txt"
    with patch('os.path.isfile', return_value=True):
        with pytest.raises(NotADirectoryError):
            float_layer_h_gen(parsed_model, save_dir=save_dir)

def test_float_layer_h_gen_given_save_name_with_path_separators_when_normal_operation_then_fail():
    parsed_model = {"name": "model"}
    save_name = "path/to/file"
    with pytest.raises(ValueError):
        float_layer_h_gen(parsed_model, save_name=save_name)