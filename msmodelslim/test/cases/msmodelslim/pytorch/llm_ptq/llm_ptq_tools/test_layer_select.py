# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.layer_select import (
    LayerSelector,
    StdMethod,
)


class SimpleLLM(nn.Module):
    """A simple model with linear layers for testing."""
    def __init__(self, input_dim=64, hidden_dim=64, output_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.GELU()
    
    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


class TestLayerSelector:
    def setup_method(self):
        self.model = SimpleLLM()
        self.calib_data = [
            [torch.randn(2, 64)],
            [torch.randn(3, 64)]
        ]
        
    def test_layer_selector_init(self):
        # Test initialization with default parameters
        selector = LayerSelector(self.model, range_method="std")
        assert selector.model == self.model
        assert len(selector.layer_names) == 2
        assert isinstance(selector.range_method, StdMethod)
        
        # Test initialization with specific layer names
        selector = LayerSelector(self.model, layer_names=['fc1'], range_method="std")
        assert len(selector.layer_names) == 1
        assert 'fc1' in selector.layer_names
        
        # Test initialization with invalid model type
        with pytest.raises(TypeError):
            LayerSelector("not a model", range_method="std")
            
        # Test initialization with invalid layer names
        with pytest.raises(ValueError):
            LayerSelector(self.model, layer_names=['invalid_layer'], range_method="std")
            
        # Test initialization with invalid range method
        with pytest.raises(ValueError):
            LayerSelector(self.model, range_method="invalid_method")
            
    def test_layer_selector_run(self):
        selector = LayerSelector(self.model, range_method="std")
        selector.run(self.calib_data)
        
        assert len(selector.layer_scores) == 2  # One for each layer
        
        # Test with invalid calibration data
        with pytest.raises(TypeError):
            selector.run("not a list")
            
    def test_select_layers_by_threshold(self):
        selector = LayerSelector(self.model, range_method="std")
        selector.run(self.calib_data)
        
        # Set layer scores directly for deterministic testing
        selector.layer_scores = [
            {'name': 'fc1', 'score': 5.0},
            {'name': 'fc2', 'score': 3.0}
        ]
        
        # Test with threshold that selects all layers
        layers = selector.select_layers_by_threshold(0.5)
        assert len(layers) == 2
        assert 'fc1' in layers
        assert 'fc2' in layers
        
        # Test with threshold that selects only some layers
        layers = selector.select_layers_by_threshold(4.0)
        assert len(layers) == 1
        assert 'fc1' in layers
        assert 'fc2' not in layers
        
        # Test with threshold that selects no layers
        layers = selector.select_layers_by_threshold(10.0)
        assert len(layers) == 0
        
        # Test with invalid threshold
        with pytest.raises(ValueError):
            selector.select_layers_by_threshold(-1.0)
            
    def test_select_layers_by_disable_level(self):
        selector = LayerSelector(self.model, range_method="std")
        selector.run(self.calib_data)
        
        # Set layer groups directly for deterministic testing
        selector.layer_groups = [
            [{'name': 'fc1', 'score': 5.0}],
            [{'name': 'fc2', 'score': 3.0}]
        ]
        
        # Test with level that selects only the first group
        layers = selector.select_layers_by_disable_level(1)
        assert len(layers) == 1
        assert 'fc1' in layers
        
        # Test with level that selects both groups
        layers = selector.select_layers_by_disable_level(2)
        assert len(layers) == 2
        assert 'fc1' in layers
        assert 'fc2' in layers
        
        # Test with level that exceeds the number of groups
        layers = selector.select_layers_by_disable_level(5)
        assert len(layers) == 2
        
        # Test with level 0 (should select no layers)
        layers = selector.select_layers_by_disable_level(0)
        assert len(layers) == 0
        
        # Test with invalid level
        with pytest.raises(ValueError):
            selector.select_layers_by_disable_level(-1)
        with pytest.raises(TypeError):
            selector.select_layers_by_disable_level("not an int")
            
    def test_layers_with_same_score(self):
        selector = LayerSelector(self.model, range_method="std")
        selector.run(self.calib_data)
        
        # Create a scenario where both layers have the same score
        # by setting them in the same group
        selector.layer_groups = [
            [{'name': 'fc1', 'score': 5.0}, {'name': 'fc2', 'score': 5.0}]
        ]
        
        # Test that both layers with the same score are selected together
        layers = selector.select_layers_by_disable_level(1)
        assert len(layers) == 2
        assert 'fc1' in layers
        assert 'fc2' in layers 