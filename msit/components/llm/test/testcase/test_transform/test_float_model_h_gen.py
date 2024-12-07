import pytest
import os
from unittest.mock import patch, MagicMock
from msit_llm.transform.torch_to_float_atb.float_model_h_gen import float_model_h_gen

# Mocking the necessary imports and functions
@pytest.fixture(autouse=True)
def mock_dependencies():
    with patch('msit_llm.transform.torch_to_float_atb.float_model_h_templates.COPYRIGHT_HEADER', "COPYRIGHT {year} {licenses_url}"), \
         patch('msit_llm.transform.torch_to_float_atb.float_model_h_templates.INCLUDE_HEADER_FORMATTER', "#include <{model_name_upper}.h>"), \
         patch('msit_llm.transform.torch_to_float_atb.float_model_h_templates.BASIC_CLASS_FORMATTER', "class {model_name_lower} {{ {STRUCT_PARAM_FORMATTER} }}"), \
         patch('msit_llm.transform.torch_to_float_atb.float_model_h_templates.STRUCT_PARAM_FORMATTER', "struct_param"), \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_name', return_value="default_name"), \
         patch('msit_llm.transform.torch_to_float_atb.utils.init_save_dir', return_value="/default/dir"), \
         patch('msit_llm.transform.utils.write_file'), \
         patch('components.utils.install.get_public_url', return_value="http://example.com/licenses"):
        yield

# Test cases
def test_float_model_h_gen_given_default_parameters_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelA"}
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELA.h>class modela { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_no_name_in_parsed_model_when_normal_execution_then_success():
    # Arrange
    parsed_model = {}
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODEL.h>class model { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_custom_save_name_and_dir_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelB"}
    save_name = "custom_name"
    save_dir = "/tmp"
    expected_save_path = os.path.join(save_dir, save_name + ".h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELB.h>class modelb { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_name, save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_only_save_name_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelC"}
    save_name = "custom_name"
    expected_save_path = os.path.join("/default/dir", save_name + ".h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELC.h>class modelc { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_only_save_dir_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelD"}
    save_dir = "/tmp"
    expected_save_path = os.path.join(save_dir, "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELD.h>class modeld { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_empty_parsed_model_when_normal_execution_then_success():
    # Arrange
    parsed_model = {}
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODEL.h>class model { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_unexpected_keys_in_parsed_model_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"unexpected_key": "value"}
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODEL.h>class model { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_empty_save_name_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelE"}
    save_name = ""
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELE.h>class modele { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_empty_save_dir_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelF"}
    save_dir = ""
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELF.h>class modelf { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_parsed_model_is_none_when_normal_execution_then_failure():
    # Arrange
    parsed_model = None

    # Act & Assert
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model)

def test_float_model_h_gen_given_save_name_is_none_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelG"}
    save_name = None
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELG.h>class modelg { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_save_dir_is_none_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelH"}
    save_dir = None
    expected_save_path = os.path.join("/default/dir", "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELH.h>class modelh { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_save_dir_is_relative_path_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelI"}
    save_dir = "relative/path"
    expected_save_path = os.path.join(save_dir, "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELI.h>class modeli { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr

def test_float_model_h_gen_given_save_dir_does_not_exist_when_normal_execution_then_success():
    # Arrange
    parsed_model = {"name": "ModelJ"}
    save_dir = "/non/existent/dir"
    expected_save_path = os.path.join(save_dir, "default_name.h")
    expected_rr = "COPYRIGHT 2023 http://example.com/licenses#include <MODELJ.h>class modelj { struct_param }"

    # Act
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)

    # Assert
    assert save_path == expected_save_path
    assert rr == expected_rr