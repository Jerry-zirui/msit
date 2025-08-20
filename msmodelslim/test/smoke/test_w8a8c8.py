#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest
import torch
import torch.nn as nn
from transformers import DynamicCache

from msmodelslim.app.quant_service.modelslim_v1 import quant_model
from msmodelslim.quant.ir import W8A8StaticFakeQuantLinear
from .base import SessionTestCaseBase, is_npu_available


class SimpleAttention(nn.Module):
    """Simple attention module with KV cache support"""
    
    def __init__(self, hidden_size, num_heads, layer_idx):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.layer_idx = layer_idx
        # Query, Key, Value projections
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        self.scale = self.head_dim ** -0.5
    
    def forward(self, hidden_states, cache=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query = query.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Update cache with new key/value states
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        
        # Compute attention scores
        attn_weights = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_weights, dim=-1)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        output = self.o_proj(attn_output)
        
        return output


class SimpleDecoderLayer(nn.Module):
    """Simple decoder layer with attention and MLP"""
    
    def __init__(self, hidden_size, num_heads, intermediate_size, layer_idx):
        super().__init__()
        self.self_attn = SimpleAttention(hidden_size, num_heads, layer_idx)
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        
        # MLP layers
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.activation = nn.SiLU()
    
    def forward(self, hidden_states, cache=None):
        # Self attention
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cache=cache)
        hidden_states = residual + hidden_states
        
        # MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        gate = self.activation(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        hidden_states = self.down_proj(gate * up)
        hidden_states = residual + hidden_states
        
        return (hidden_states,)


class SimpleLLM(nn.Module):
    """Simple LLM model with dynamic cache support"""
    
    def __init__(self, vocab_size=20, hidden_size=32, num_layers=2, num_heads=4):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            SimpleDecoderLayer(hidden_size, num_heads, hidden_size * 2, i)
            for i in range(num_layers)
        ])
        
        # Final layer norm and output projection
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    
    def forward(self, input_ids, cache=None):
        # Embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Through decoder layers
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, cache=cache)
            hidden_states = hidden_states[0]

        # Final processing
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        
        return logits


@pytest.mark.parametrize("test_device, test_dtype", [
    pytest.param("cpu", torch.float32),
    pytest.param("npu", torch.float16, marks=pytest.mark.skipif(not is_npu_available(), reason="NPU not available")),
])
@pytest.mark.smoke
class TestDynamicCacheQuantization(SessionTestCaseBase):
    """Test dynamic cache quantization functionality"""

    def yaml_file_name(self) -> str:
        return "w8a8c8.yaml"

    @pytest.fixture(autouse=True)
    def setup_test_model(self):
        """Setup test model parameters"""
        self.batch_size = 2
        self.seq_len = 8
        self.vocab_size = 20
        self.hidden_size = 32
        self.num_layers = 2
        self.num_heads = 4

    def create_model(self):
        """Create a simple LLM model"""
        return SimpleLLM(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_heads=self.num_heads
        )

    @property
    def calib_data(self):
        """Generate calibration data"""
        return [
            torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
            for _ in range(3)
        ]

    def test_dynamic_cache_quantization_basic(self, test_device, test_dtype):
        """Test basic dynamic cache quantization functionality"""
        with torch.device(test_device):
            torch.set_default_dtype(test_dtype)
            model = self.create_model()
            
            # Record original linear layers
            linear_names = set()
            attention_names = set()
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    linear_names.add(name)
                if isinstance(module, SimpleAttention):
                    attention_names.add(name)
            
            # Execute quantization
            quant_model(model, self.session_cfg, self.calib_data)
            
            # Check that linear layers are quantized
            quantized_count = 0
            for name in linear_names:
                module = model.get_submodule(name)
                if isinstance(module, W8A8StaticFakeQuantLinear):
                    quantized_count += 1
            
            # Verify some linear layers are quantized
            assert quantized_count > 0, "No linear layers were quantized"
            
            # Test inference without cache
            test_input = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
            output = model(test_input)
            
            # Verify output shape
            assert output.shape == (self.batch_size, self.seq_len, self.vocab_size)

    def test_dynamic_cache_functionality(self, test_device, test_dtype):
        """Test model functionality with dynamic cache"""
        with torch.device(test_device):
            torch.set_default_dtype(test_dtype)
            model = self.create_model()
            
            # Execute quantization
            quant_model(model, self.session_cfg, self.calib_data)
            
            # Test inference with cache
            cache = DynamicCache()
            test_input = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
            
            # First forward pass
            output1 = model(test_input, cache=cache)
            assert output1.shape == (self.batch_size, self.seq_len, self.vocab_size)
            
            # Check cache is populated
            assert len(cache.key_cache) == self.num_layers
            assert len(cache.value_cache) == self.num_layers
            
            # Second forward pass with same cache
            new_input = torch.randint(0, self.vocab_size, (self.batch_size, 1))
            output2 = model(new_input, cache=cache)
            assert output2.shape == (self.batch_size, 1, self.vocab_size)
            
            # Check cache size increased
            for layer_idx in range(self.num_layers):
                key_cache_shape = cache.key_cache[layer_idx].shape
                value_cache_shape = cache.value_cache[layer_idx].shape
                
                expected_seq_len = self.seq_len + 1  # Original + new token
                assert key_cache_shape[2] == expected_seq_len
                assert value_cache_shape[2] == expected_seq_len

    def test_cache_quantization_effects(self, test_device, test_dtype):
        """Test that cache quantization doesn't break functionality"""
        with torch.device(test_device):
            torch.set_default_dtype(test_dtype)
            
            # Create two identical models
            model_orig = self.create_model()
            model_quant = self.create_model()
            
            # Load same weights
            model_quant.load_state_dict(model_orig.state_dict())
            
            # Quantize only one model
            quant_model(model_quant, self.session_cfg, self.calib_data)
            
            # Test with same input
            test_input = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
            
            # Compare outputs (should be reasonably close)
            with torch.no_grad():
                output_orig = model_orig(test_input)
                output_quant = model_quant(test_input)
            
            # Check outputs have same shape
            assert output_orig.shape == output_quant.shape
            
            # Check outputs are not identical (due to quantization)
            assert not torch.equal(output_orig, output_quant)
            
            # Check outputs are reasonably close (within quantization error)
            mse = torch.mean((output_orig - output_quant) ** 2)
            assert mse < 1.0  # Reasonable threshold for quantization error 