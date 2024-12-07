import pytest
import os
from msit_llm.transform.torch_to_float_atb.flash_causal_py_gen import flash_causal_py_gen, match
from msit_llm.transform.torch_to_float_atb import utils
from msit_llm.transform.utils import write_file
from components.utils.install import get_public_url

# 模拟依赖项
class MockParsedModel:
    def __init__(self, weight_names, acl_inputs_name):
        self.weight_names = weight_names
        self.acl_inputs_name = acl_inputs_name

    def get(self, key, default=None):
        return getattr(self, key, default)

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("msit_llm.transform.torch_to_float_atb.utils.init_save_name", lambda x: x)
    monkeypatch.setattr("msit_llm.transform.torch_to_float_atb.utils.init_save_dir", lambda x, sub_dir: os.path.join(x, sub_dir))
    monkeypatch.setattr("msit_llm.transform.utils.write_file", lambda path, content: None)
    monkeypatch.setattr("components.utils.install.get_public_url", lambda x: "http://example.com")

def test_match_given_keyword_lists_when_match_then_success():
    keyword_lists = [["INPUT ID"], ["POSITION ID"]]
    acl_inputs_name = ["input_ids", "position_ids"]
    result = match(keyword_lists, acl_inputs_name)
    assert result == "input_ids"

def test_match_given_keyword_lists_when_no_match_then_placeholder():
    keyword_lists = [["INPUT ID"], ["POSITION ID"]]
    acl_inputs_name = ["input_embeddings", "position_embeddings"]
    result = match(keyword_lists, acl_inputs_name)
    assert result == "PLACEHOLDER"

def test_flash_causal_py_gen_given_valid_parsed_model_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_invalid_parsed_model_when_generate_then_error():
    parsed_model = {}
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_save_name_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_name = "custom_name"
    save_path, rr = flash_causal_py_gen(parsed_model, save_name=save_name, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert save_name in save_path
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_save_dir_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_save_name_and_save_dir_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = flash_causal_py_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_weight_names_when_generate_then_error():
    parsed_model = MockParsedModel({}, [])
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_acl_inputs_name_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    parsed_model = MockParsedModel(weight_names, [])
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_model_name_when_generate_then_success(tmp_path):
    weight_names = {
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "PLACEHOLDER" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_model_prefix_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_lmhead_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_model_name_in_atb_framework_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_qkv_sep_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "mlp_sep": "test_mlp_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_mlp_sep_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
    }
    acl_inputs_name = ["input_ids", "position_ids"]
    parsed_model = MockParsedModel(weight_names, acl_inputs_name)
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_when_generate_then_error():
    parsed_model = MockParsedModel({}, [])
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_acl_inputs_name_when_generate_then_success(tmp_path):
    weight_names = {
        "model_name": "test_model",
        "model_prefix": "test_prefix",
        "lmhead": "test_lmhead",
        "model_name_in_atb_framework": "test_framework",
        "qkv_sep": "test_qkv_sep",
        "mlp_sep": "test_mlp_sep",
    }
    parsed_model = MockParsedModel(weight_names, [])
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "PLACEHOLDER" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_error():
    parsed_model = MockParsedModel({}, [])
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel({}, [])
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "PLACEHOLDER" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_error():
    parsed_model = MockParsedModel({}, [])
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel({}, [])
    save_path, rr = flash_causal_py_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "PLACEHOLDER" in rr

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_error():
    parsed_model = MockParsedModel({}, [])
    with pytest.raises(AttributeError):
        flash_causal_py_gen(parsed_model)

def test_flash_causal_py_gen_given_valid_parsed_model_with_missing_all_weight_names_and_acl_inputs_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsed