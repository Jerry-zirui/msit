# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from msit_llm import seed_all


def get_moder_output(seed, config):
    """Helper function to get model output for a given seed and config."""
    seed_all(seed=seed)
    model = LlamaForCausalLM(config).eval()
    output = model(torch.arange(32)[None].long())
    # Extract the tensor from the output object
    return output.logits


def test_same_seed_same_output():
    """Test that model produces the same output for the same seed."""
    config = LlamaConfig()
    config.num_hidden_layers = 2
    config.hidden_size = 1024
    config.intermediate_size = 4096 # smaller

    output1 = get_moder_output(seed=1, config=config)
    output2 = get_moder_output(seed=1, config=config)

    assert torch.equal(output1, output2), "Output shoule be the same for the same seed"


def test_different_seed_different_output():
    """Test that model produces the different output for the different seeds."""
    config = LlamaConfig()
    config.num_hidden_layers = 2
    config.hidden_size = 1024
    config.intermediate_size = 4096 # smaller

    output1 = get_moder_output(seed=1, config=config)
    output2 = get_moder_output(seed=2, config=config)

    assert not torch.equal(output1, output2), "Output shoule be the different for the different seeds"


def test_invalid_seed():
    """Test that an invalid seed raises an appropriate error."""
    config = LlamaConfig()
    config.num_hidden_layers = 2
    config.hidden_size = 1024
    config.intermediate_size = 4096 # smaller

    # Test non-integer seed
    with pytest.raises(argparse.ArgumentTypeError):
        seed_all(seed='invalid_seed')
    