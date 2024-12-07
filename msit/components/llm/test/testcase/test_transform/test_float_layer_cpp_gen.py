import pytest
import os
import time
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.float_layer_cpp_gen import float_layer_cpp_gen
from msit_llm.transform.torch_to_float_atb import utils
from msit_llm.transform.utils import write_file
from components.utils.install import get_public_url

# Mocking external dependencies
@pytest.fixture(autouse=True)
def mock_external_dependencies():
    with patch('msit_llm.transform.torch_to_float_atb.float_layer_cpp_templates', 
               CPP_COPYRIGHT_HEADER="Copyright {year} {licenses_url}",
               all_atb_operation_headers=["header1.h", "header2.h"],
               DECODER_LAYER_FORMATTER="decoder_layer",
               ATTENTION_FORMATTER="attention",
               RESIDUAL_ADD_FORMATTER="residual_add",
               MLP_FORMATTER="mlp",
               MLP_RESIDUAL_ADD_FORMATTER="mlp_residual_add",
               PARSE_PARAM_FORMATTER="parse_param",
               BIND_PARAM_HOST_TENSOR_FORMATTER="bind_param_host_tensor",
               BASIC_CLASS_FORMATTER="basic_class_formatter"):
        with patch('msit_llm.transform.torch_to_float_atb.utils.init_save_name', return_value="decoder_layer"):
            with patch('msit_llm.transform.torch_to_float_atb.utils.init_save_dir', return_value="save_dir"):
                with patch('msit_llm.transform.utils.write_file') as mock_write_file:
                    with patch('components.utils.install.get_public_url', return_value="http://example.com"):
                        yield mock_write_file

# Test cases
def test_float_layer_cpp_gen_given_default_params_when_normal_operation_then_success(mock_write_file):
    parsed_model = {"name": "model"}
    save_path, rr = float_layer_cpp_gen(parsed_model)
    assert save_path == os.path.join("save_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_custom_save_name_when_normal_operation_then_success(mock_write_file):
    parsed_model = {"name": "model"}
    save_name = "custom_name"
    save_path, rr = float_layer_cpp_gen(parsed_model, save_name=save_name)
    assert save_path == os.path.join("save_dir", "custom_name.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_custom_save_dir_when_normal_operation_then_success(mock_write_file):
    parsed_model = {"name": "model"}
    save_dir = "custom_dir"
    save_path, rr = float_layer_cpp_gen(parsed_model, save_dir=save_dir)
    assert save_path == os.path.join("custom_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_no_model_name_when_normal_operation_then_success(mock_write_file):
    parsed_model = {}
    save_path, rr = float_layer_cpp_gen(parsed_model)
    assert save_path == os.path.join("save_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_uppercase_model_name_when_normal_operation_then_success(mock_write_file):
    parsed_model = {"name": "MODEL"}
    save_path, rr = float_layer_cpp_gen(parsed_model)
    assert save_path == os.path.join("save_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_none_parsed_model_when_operation_then_fail():
    with pytest.raises(AttributeError):
        float_layer_cpp_gen(None)

def test_float_layer_cpp_gen_given_special_characters_in_save_name_when_operation_then_success(mock_write_file):
    parsed_model = {"name": "model"}
    save_name = "custom!@#$%^&*()"
    save_path, rr = float_layer_cpp_gen(parsed_model, save_name=save_name)
    assert save_path == os.path.join("save_dir", "custom!@#$%^&*().cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_non_existent_save_dir_when_operation_then_success(mock_write_file):
    parsed_model = {"name": "model"}
    save_dir = "non_existent_dir"
    save_path, rr = float_layer_cpp_gen(parsed_model, save_dir=save_dir)
    assert save_path == os.path.join("non_existent_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_long_model_name_when_operation_then_success(mock_write_file):
    parsed_model = {"name": "a" * 300}
    save_path, rr = float_layer_cpp_gen(parsed_model)
    assert save_path == os.path.join("save_dir", "decoder_layer.cpp")
    assert "Copyright" in rr
    mock_write_file.assert_called_once_with(save_path, rr)

def test_float_layer_cpp_gen_given_missing_template_when_operation_then_fail():
    with patch('msit_llm.transform.torch_to_float_atb.float_layer_cpp_templates', 
               CPP_COPYRIGHT_HEADER=None,
               all_atb_operation_headers=["header1.h", "header2.h"],
               DECODER_LAYER_FORMATTER="decoder_layer",
               ATTENTION_FORMATTER="attention",
               RESIDUAL_ADD_FORMATTER="residual_add",
               MLP_FORMATTER="mlp",
               MLP_RESIDUAL_ADD_FORMATTER="mlp_residual_add",
               PARSE_PARAM_FORMATTER="parse_param",
               BIND_PARAM_HOST_TENSOR_FORMATTER="bind_param_host_tensor",
               BASIC_CLASS_FORMATTER="basic_class_formatter"):
        with pytest.raises(TypeError):
            float_layer_cpp_gen({"name": "model"})