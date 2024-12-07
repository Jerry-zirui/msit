import pytest
import torch
from transformers import AutoConfig
from msit_llm.transform.torch_to_atb_python.run_vl import CausalLM
from msit_llm.transform.utils import load_model_dict

# Mocking the necessary dependencies
class MockATBModel:
    def __init__(self, model):
        pass

    def set_weights(self, state_dict):
        pass

    def forward(self, inputs_embeds, position_ids):
        return {"output": torch.zeros(1, 1, 1)}

    def init_kv_cache(self):
        pass

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("msit_llm.transform.torch_to_atb_python.run_vl.ATBModel", MockATBModel)
    monkeypatch.setattr("msit_llm.transform.utils.load_model_dict", lambda x: {"embed.weight": torch.zeros(1, 1)})

def test_causal_lm_given_valid_model_path_when_init_then_success():
    model_path = "valid_model_path"
    causal_lm = CausalLM(model_path)
    assert causal_lm is not None
    assert causal_lm.embed_tokens is not None

def test_causal_lm_given_invalid_model_path_when_init_then_warning(caplog):
    model_path = "invalid_model_path"
    with pytest.raises(Exception):
        CausalLM(model_path)
    assert "embed layer not found in model" in caplog.text

def test_causal_lm_given_valid_input_when_forward_then_success():
    model_path = "valid_model_path"
    causal_lm = CausalLM(model_path)
    inputs_embeds = torch.zeros(1, 1, 1)
    output = causal_lm.forward(inputs_embeds=inputs_embeds)
    assert output is not None
    assert output.logits.shape == (1, 1, 1)

def test_causal_lm_given_use_cache_true_when_forward_then_success():
    model_path = "valid_model_path"
    causal_lm = CausalLM(model_path)
    inputs_embeds = torch.zeros(1, 1, 1)
    output = causal_lm.forward(inputs_embeds=inputs_embeds, use_cache=True)
    assert output is not None
    assert output.logits.shape == (1, 1, 1)

def test_causal_lm_given_invalid_input_when_forward_then_error():
    model_path = "valid_model_path"
    causal_lm = CausalLM(model_path)
    with pytest.raises(Exception):
        causal_lm.forward(inputs_embeds=None)

### Test Cases for `VLForConditionalGeneration`

def test_vl_for_conditional_generation_given_valid_config_when_init_then_success():
    config = AutoConfig.from_pretrained("valid_model_path")
    vl_model = VLForConditionalGeneration(config)
    assert vl_model is not None
    assert vl_model.vision_tower is not None
    assert vl_model.multi_modal_projector is not None
    assert vl_model.language_model is not None

def test_vl_for_conditional_generation_given_invalid_config_when_init_then_error():
    with pytest.raises(Exception):
        config = AutoConfig.from_pretrained("invalid_model_path")
        VLForConditionalGeneration(config)

def test_vl_for_conditional_generation_given_valid_input_when_generate_then_success(monkeypatch):
    monkeypatch.setattr("msit_llm.transform.torch_to_atb_python.run_vl.CausalLM", lambda x: MockCausalLM())
    config = AutoConfig.from_pretrained("valid_model_path")
    vl_model = VLForConditionalGeneration(config)
    inputs = {"input_ids": torch.zeros(1, 1, 1), "attention_mask": torch.zeros(1, 1, 1)}
    generate_ids = vl_model.generate(**inputs, max_new_tokens=15)
    assert generate_ids is not None

def test_vl_for_conditional_generation_given_invalid_input_when_generate_then_error():
    config = AutoConfig.from_pretrained("valid_model_path")
    vl_model = VLForConditionalGeneration(config)
    with pytest.raises(Exception):
        vl_model.generate(input_ids=None, max_new_tokens=15)