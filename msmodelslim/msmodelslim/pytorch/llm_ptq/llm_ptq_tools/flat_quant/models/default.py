# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from collections.abc import Iterable

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (ModelStructureBridge, 
                                            AttnNormLinearPair, 
                                            AttnLinearLinearPair, 
                                            MLPNormLinearPair, 
                                            MLPLinearLinearPair)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    ModuleNameMatcher,
    model_bridge_registry
)


class DefaultStructureBridge(ModelStructureBridge):
    """Default model structure bridge, suitable for most Transformer models."""
    
    @classmethod
    def create_matcher(cls):
        """Creates a default matcher for models containing basic Transformer structures."""
        # Use safe regex patterns, limit character classes and length
        return ModuleNameMatcher([
            r"^[a-zA-Z0-9_.]{0,100}attention[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}attn[a-zA-Z0-9_.]{0,50}$", 
            r"^[a-zA-Z0-9_.]{0,100}mlp[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}feed_forward[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}ffn[a-zA-Z0-9_.]{0,50}$"
        ], match_all=False)

    def analyze_structure(self):
        """Analyzes the default model structure."""
        attn_patterns = self._get_attention_patterns()
        mlp_patterns = self._get_mlp_patterns()
        
        # Dynamically find the layers path
        self._layers_name = self._find_layers_pattern()
        
        # Collect all module names for matching
        module_names = {name for name, _ in self.model.named_modules()}
        
        # Process attention layers
        for name in module_names:
            # Find norm layer
            for norm_pattern in attn_patterns["norm_names"]:
                if norm_pattern in name:
                    # Try to find corresponding qkv projection layers
                    base_path = name.replace(norm_pattern, "")
                    qkv_linears = []
                    
                    for qkv_pattern in attn_patterns["qkv_names"]:
                        potential_names = [
                            f"{base_path}attention.{qkv_pattern}",
                            f"{base_path}self_attention.{qkv_pattern}",
                            f"{base_path}self_attn.{qkv_pattern}",
                            f"{base_path}attn.{qkv_pattern}",
                            f"{base_path}{qkv_pattern}",
                        ]
                        for potential_name in potential_names:
                            if potential_name in module_names:
                                qkv_linears.append(potential_name)
                                break
                    
                    if qkv_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(AttnNormLinearPair(self.config, name, qkv_linears, prefix_name))
                    break
        
        # Process attention output layers
        for name in module_names:
            for qkv_pattern in attn_patterns["qkv_names"]:
                if qkv_pattern in name and ("v_proj" in name or "value" in name):
                    # Find corresponding output layer
                    base_path = name.replace(qkv_pattern, "")
                    output_linears = []
                    
                    for output_pattern in attn_patterns["output_names"]:
                        potential_name = f"{base_path}{output_pattern}"
                        if potential_name in module_names:
                            output_linears.append(potential_name)
                            break
                    
                    if output_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(AttnLinearLinearPair(self.config, 
                                                                            name, 
                                                                            output_linears, 
                                                                            prefix_name))
                    break
        
        # Process MLP layers
        for name in module_names:
            # Find MLP norm layer
            for norm_pattern in mlp_patterns["norm_names"]:
                if norm_pattern in name:
                    # Try to find corresponding gate/up projection layers
                    base_path = name.replace(norm_pattern, "")
                    gate_up_linears = []
                    
                    for gate_up_pattern in mlp_patterns["gate_up_names"]:
                        potential_names = [
                            f"{base_path}mlp.{gate_up_pattern}",
                            f"{base_path}feed_forward.{gate_up_pattern}",
                            f"{base_path}ffn.{gate_up_pattern}",
                            f"{base_path}{gate_up_pattern}",
                        ]
                        for potential_name in potential_names:
                            if potential_name in module_names:
                                gate_up_linears.append(potential_name)
                                break
                    
                    if gate_up_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(MLPNormLinearPair(self.config, name, gate_up_linears, prefix_name))
                    break
        
        # Process MLP output layers
        for name in module_names:
            for gate_up_pattern in mlp_patterns["gate_up_names"]:
                has_up_pattern = ("up_proj" in name or "wi_1" in name or "fc1" in name)
                if gate_up_pattern in name and has_up_pattern:
                    # Find corresponding down layer
                    base_path = name.replace(gate_up_pattern, "")
                    down_linears = []
                    
                    for down_pattern in mlp_patterns["down_names"]:
                        potential_name = f"{base_path}{down_pattern}"
                        if potential_name in module_names:
                            down_linears.append(potential_name)
                            break
                    
                    if down_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(MLPLinearLinearPair(self.config, name, down_linears, prefix_name))
                    break

    def _get_attention_patterns(self):
        return {
            "norm_names": ["input_layernorm", "ln_1", "attention_norm", "self_attn_layer_norm"],
            "qkv_names": ["q_proj", "k_proj", "v_proj", "query", "key", "value"],
            "output_names": ["o_proj", "out_proj", "dense", "output"],
        }
    
    def _get_mlp_patterns(self):
        """Returns naming patterns for MLP layers. Subclasses can override this."""
        return {
            "norm_names": ["post_attention_layernorm", "ln_2", "ffn_norm", "final_layer_norm"],
            "gate_up_names": ["gate_proj", "up_proj", "fc1", "wi_0", "wi_1", "c_fc"],
            "down_names": ["down_proj", "fc2", "wo", "c_proj"],
        }
    
    def _find_layers_pattern(self):
        """Finds the pattern for the main transformer layers block."""
        for name, module in self.model.named_modules():
            if isinstance(module, Iterable) and len(name.split('.')) <= 3:
                # Check if it is a layer container
                if len(list(module)) > 1:  # Contains multiple sub-layers
                    # Check if submodules contain attention or mlp
                    for sub_name, _ in module.named_modules():
                        if any(pattern in sub_name.lower() for pattern in ['attn', 'mlp', 'attention']):
                            return name
        return "layers"  # Default value

# Register the default bridge with the lowest priority
model_bridge_registry.register(
    DefaultStructureBridge, 
    DefaultStructureBridge.create_matcher(),
    priority=0
)