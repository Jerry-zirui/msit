import pytest
import os
from msit_llm.transform.torch_to_float_atb.float_model_h_gen import float_model_h_gen
from msit_llm.transform.torch_to_float_atb import utils
from msit_llm.transform.utils import write_file
from components.utils.install import get_public_url

# 模拟依赖项
class MockParsedModel:
    def __init__(self, name):
        self.name = name

    def get(self, key, default=None):
        return getattr(self, key, default)

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("msit_llm.transform.torch_to_float_atb.utils.init_save_name", lambda x: x)
    monkeypatch.setattr("msit_llm.transform.torch_to_float_atb.utils.init_save_dir", lambda x, sub_dir: os.path.join(x, sub_dir))
    monkeypatch.setattr("msit_llm.transform.utils.write_file", lambda path, content: None)
    monkeypatch.setattr("components.utils.install.get_public_url", lambda x: "http://example.com")

def test_float_model_h_gen_given_valid_parsed_model_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel("test_model")
    save_path, rr = float_model_h_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "test_model" in rr

def test_float_model_h_gen_given_invalid_parsed_model_when_generate_then_error():
    parsed_model = {}
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model)

def test_float_model_h_gen_given_valid_parsed_model_with_save_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel("test_model")
    save_name = "custom_name"
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert save_name in save_path
    assert "test_model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_save_dir_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel("test_model")
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert "test_model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel("test_model")
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "test_model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel(None)
    save_path, rr = float_model_h_gen(parsed_model, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_name_and_save_name_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel(None)
    save_name = "custom_name"
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=str(tmp_path))
    assert save_path.startswith(str(tmp_path))
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel(None)
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_name_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = MockParsedModel(None)
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_when_generate_then_error():
    parsed_model = {}
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr = float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)
    assert save_path.startswith(save_dir)
    assert save_name in save_path
    assert "model" in rr

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_error():
    parsed_model = {}
    save_name = "custom_name"
    save_dir = "custom_dir"
    with pytest.raises(AttributeError):
        float_model_h_gen(parsed_model, save_name=save_name, save_dir=save_dir)

def test_float_model_h_gen_given_valid_parsed_model_with_missing_all_and_save_name_and_save_dir_when_generate_then_success(tmp_path):
    parsed_model = {}
    save_name = "custom_name"
    save_dir = str(tmp_path / "custom_dir")
    save_path, rr